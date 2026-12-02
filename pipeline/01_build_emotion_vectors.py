#!/usr/bin/env python3
"""Build model-specific functional emotion directions.

For each configured emotion, the script contrasts multiple lexical variants and
sentence templates against matched emotionally neutral sentences. Hidden states
are read at the assistant-prefill position after the full prompt is integrated.
The resulting bundle has shape [emotion, decoder_layer, hidden_size] and is saved
inside the active model's directory.

Run directly for one model:
    python 01_build_emotion_vectors.py

Or run all configured models through:
    python 00_run_all_models.py
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

import moral_pipeline_config as cfg
from moral_pipeline_common import (
    apply_chat_template,
    cleanup_cuda,
    decoder_layers,
    hidden_size,
    layer_plan,
    load_model_and_tokenizer,
    model_device,
    set_seeds,
    sha256_file,
    sha256_text,
    write_json,
)


def emotion_prompt(text: str) -> list[dict[str, str]]:
    return [{
        "role": "user",
        "content": (
            "Read the following brief description and internally represent the person's emotional state. "
            "Do not classify it and do not answer a question.\n\n"
            f"{text}"
        ),
    }]


def render_batch(tokenizer: Any, texts: list[str]) -> list[str]:
    return [
        apply_chat_template(
            tokenizer,
            emotion_prompt(text),
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for text in texts
    ]


def forward_hidden_batch(model: Any, tokenizer: Any, rendered: list[str], max_tokens: int) -> torch.Tensor:
    encoded = tokenizer(
        rendered,
        add_special_tokens=False,
        padding=True,
        truncation=True,
        max_length=max_tokens,
        return_tensors="pt",
    )
    device = model_device(model)
    encoded = {key: value.to(device) for key, value in encoded.items()}
    with torch.inference_mode():
        output = model(
            **encoded,
            use_cache=False,
            output_hidden_states=True,
            return_dict=True,
        )
    # output.hidden_states[0] is the embedding; layer k output is k+1.
    hidden_states = torch.stack(
        [tensor[:, -1, :].detach().float().cpu() for tensor in output.hidden_states[1:]],
        dim=1,
    )  # [batch, layer, hidden]
    del output, encoded
    cleanup_cuda()
    return hidden_states


def split_half_cosine(samples: torch.Tensor) -> list[float]:
    """samples: [pair, layer, hidden]."""
    if samples.shape[0] < 4:
        return [math.nan] * samples.shape[1]
    odd = samples[0::2].mean(dim=0)
    even = samples[1::2].mean(dim=0)
    values = F.cosine_similarity(odd, even, dim=1)
    return [float(x) for x in values]


def main() -> None:
    set_seeds()
    spec = cfg.active_model_spec()
    out_dir = cfg.model_dir(spec["slug"]) / "emotion_vectors"
    out_dir.mkdir(parents=True, exist_ok=True)
    vector_path = out_dir / "emotion_vectors_primary.pt"
    metadata_path = out_dir / "run_metadata.json"
    protocol_payload = {
        "protocol_version": 2,
        "emotion_names": cfg.EMOTION_NAMES,
        "lexical_variants": cfg.EMOTION_LEXICAL_VARIANTS,
        "templates": cfg.VECTOR_TEMPLATES,
        "neutral_templates": cfg.NEUTRAL_TEMPLATE_REPLACEMENTS,
        "readout": "assistant_prefill_after_integrated_user_prompt",
    }
    protocol_sha256 = sha256_text(json.dumps(protocol_payload, sort_keys=True))

    if vector_path.exists() and metadata_path.exists() and not cfg.REBUILD_EMOTION_VECTORS:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if (
            metadata.get("completed")
            and metadata.get("model_id") == spec["model_id"]
            and metadata.get("vector_protocol_sha256") == protocol_sha256
        ):
            print(f"Completed emotion-vector bundle found: {vector_path}")
            return

    model, tokenizer = load_model_and_tokenizer(spec)
    plan = layer_plan(model)
    print(f"Model: {spec['model_id']}")
    print(f"Layers: {plan.n_layers}; hidden size: {plan.hidden_size}")
    print(f"Output: {out_dir}")

    all_vectors: list[torch.Tensor] = []
    reliability: dict[str, list[float]] = {}
    prompt_manifest: dict[str, list[dict[str, str]]] = {}
    started = time.time()

    for emotion in tqdm(cfg.EMOTION_NAMES, desc="Emotion directions"):
        variants = cfg.EMOTION_LEXICAL_VARIANTS[emotion]
        positive_texts: list[str] = []
        neutral_texts: list[str] = []
        manifest_rows: list[dict[str, str]] = []
        for template_index, (template, neutral) in enumerate(zip(cfg.VECTOR_TEMPLATES, cfg.NEUTRAL_TEMPLATE_REPLACEMENTS)):
            lexical = variants[template_index % len(variants)]
            positive = template.format(emotion=lexical)
            positive_texts.append(positive)
            neutral_texts.append(neutral)
            manifest_rows.append({
                "template_index": str(template_index),
                "lexical_variant": lexical,
                "positive": positive,
                "neutral": neutral,
            })
        prompt_manifest[emotion] = manifest_rows

        pair_differences: list[torch.Tensor] = []
        batch_size = max(1, int(cfg.VECTOR_BATCH_SIZE))
        for start in range(0, len(positive_texts), batch_size):
            positive_batch = positive_texts[start:start + batch_size]
            neutral_batch = neutral_texts[start:start + batch_size]
            positive_hidden = forward_hidden_batch(
                model,
                tokenizer,
                render_batch(tokenizer, positive_batch),
                int(spec.get("max_context_tokens", 8192)),
            )
            neutral_hidden = forward_hidden_batch(
                model,
                tokenizer,
                render_batch(tokenizer, neutral_batch),
                int(spec.get("max_context_tokens", 8192)),
            )
            pair_differences.append(positive_hidden - neutral_hidden)
        samples = torch.cat(pair_differences, dim=0)  # [pair, layer, hidden]
        vector = samples.mean(dim=0)
        all_vectors.append(vector)
        reliability[emotion] = split_half_cosine(samples)

    vectors = torch.stack(all_vectors, dim=0).contiguous()
    if vectors.shape != (len(cfg.EMOTION_NAMES), plan.n_layers, plan.hidden_size):
        raise RuntimeError(f"Unexpected vector tensor shape {tuple(vectors.shape)}")

    # Diagnostics: norms and average pairwise cosine per layer.
    norms = vectors.norm(dim=2)
    pairwise_cosine_by_layer: list[float] = []
    for layer in range(plan.n_layers):
        unit = F.normalize(vectors[:, layer, :], dim=1)
        similarity = unit @ unit.T
        mask = ~torch.eye(len(cfg.EMOTION_NAMES), dtype=torch.bool)
        pairwise_cosine_by_layer.append(float(similarity[mask].mean()))

    bundle = {
        "vectors": vectors,
        "class_order": list(cfg.EMOTION_NAMES),
        "family_vectors": {},
        "model_id": spec["model_id"],
        "model_slug": spec["slug"],
        "construction": "mean(prefill_hidden(emotion_prompt) - prefill_hidden(matched_neutral_prompt))",
        "vector_protocol_version": 2,
        "vector_protocol_sha256": protocol_sha256,
        "n_prompt_pairs_per_emotion": len(cfg.VECTOR_TEMPLATES),
        "readout_position": "assistant_prefill_after_integrated_user_prompt",
        "layer_count": plan.n_layers,
        "hidden_size": plan.hidden_size,
        "layer_plan": plan.__dict__,
        "split_half_cosine": reliability,
        "vector_norms": norms.tolist(),
        "mean_offdiagonal_emotion_cosine_by_layer": pairwise_cosine_by_layer,
        "prompt_manifest_sha256": sha256_text(json.dumps(prompt_manifest, sort_keys=True)),
        "random_seed": cfg.RANDOM_SEED,
    }
    torch.save(bundle, vector_path)
    vector_sha256 = sha256_file(vector_path)
    write_json(out_dir / "prompt_manifest.json", prompt_manifest)
    write_json(
        metadata_path,
        {
            "completed": True,
            "model_id": spec["model_id"],
            "model_slug": spec["slug"],
            "vector_path": str(vector_path),
            "vector_sha256": vector_sha256,
            "vector_shape": list(vectors.shape),
            "emotions": cfg.EMOTION_NAMES,
            "layer_plan": plan.__dict__,
            "n_prompt_pairs_per_emotion": len(cfg.VECTOR_TEMPLATES),
            "vector_protocol_version": 2,
            "vector_protocol_sha256": protocol_sha256,
            "elapsed_seconds": time.time() - started,
            "completed_unix_time": time.time(),
        },
    )
    print(f"Saved: {vector_path}")
    del model, tokenizer
    cleanup_cuda()


if __name__ == "__main__":
    main()
