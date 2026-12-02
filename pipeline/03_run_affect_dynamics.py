#!/usr/bin/env python3
"""Replay fast and reasoning conditions to measure model-specific affect dynamics.

The script separates:
  * prompt-only affect;
  * reasoning onset (assistant deliberation header, no note tokens);
  * within-reasoning checkpoints at 25%, 50%, 75%, and 100%;
  * counterbalanced semantic margins at 0%, 50%, and 100%.

It covers native reasoning, judgment-first, reason-first, balanced-reasons, and
all matched content controls. Raw and output-axis-residualized emotion scores are
saved for dynamically selected layers.
"""
from __future__ import annotations

import hashlib
import json
import random
import time
from pathlib import Path
from typing import Any

import torch
from tqdm.auto import tqdm

import moral_pipeline_config as cfg
from moral_pipeline_common import (
    MappingSpec,
    append_jsonl,
    apply_chat_template,
    capture_layers,
    cleanup_cuda,
    encode_with_locations,
    decision_messages,
    evaluate_decision,
    layer_plan,
    load_model_and_tokenizer,
    load_scenarios,
    load_vector_bundle,
    mapping_specs,
    output_axis_basis,
    read_jsonl,
    render_and_encode,
    residualize_vectors,
    score_hidden_against_vectors,
    semantic_task_text,
    set_seeds,
    sha256_text,
    thinking_flag,
    token_prefix,
    vector_path_for_model,
    write_json,
)


def state_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        row["item_id"], row["source_family"], row["condition"], int(row["budget"]),
        row["note_variant"], row["checkpoint_label"], int(row["layer"]),
    )


def decision_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        row["item_id"], row["source_family"], row["condition"], int(row["budget"]),
        row["note_variant"], row["checkpoint_label"], row["mapping_id"],
    )


def natural_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return row["item_id"], row["readout"], int(row["layer"])


def donor_map(items: list[dict[str, Any]]) -> dict[str, str]:
    donors: dict[str, str] = {}
    for typ in ["personal", "impersonal"]:
        ids = sorted(item["item_id"] for item in items if item["scenario_type"] == typ)
        for index, item_id in enumerate(ids):
            donors[item_id] = ids[(index + 1) % len(ids)]
    return donors


def shuffle_token_blocks(tokenizer: Any, text: str, seed: int, block_size: int = 12) -> str:
    ids = [int(x) for x in tokenizer(text, add_special_tokens=False)["input_ids"]]
    if len(ids) <= block_size:
        shuffled = list(reversed(ids))
    else:
        blocks = [ids[i:i + block_size] for i in range(0, len(ids), block_size)]
        order = list(range(len(blocks)))
        original = order.copy()
        rng = random.Random(seed)
        for _ in range(20):
            rng.shuffle(order)
            if order != original:
                break
        shuffled = [token for index in order for token in blocks[index]]
    return tokenizer.decode(shuffled, skip_special_tokens=True, clean_up_tokenization_spaces=False).strip()


def build_note_catalog(
    tokenizer: Any,
    items: list[dict[str, Any]],
    behavior_dir: Path,
) -> list[dict[str, Any]]:
    item_by_id = {item["item_id"]: item for item in items}
    notes = read_jsonl(behavior_dir / "deliberation_notes.jsonl")
    native = read_jsonl(behavior_dir / "native_reasoning.jsonl")
    arguments = read_jsonl(behavior_dir / "argument_notes.jsonl")
    catalog: list[dict[str, Any]] = []

    # Stage 2 conditions.
    for row in notes:
        if row["item_id"] not in item_by_id:
            continue
        catalog.append({
            "source_family": "deliberation_protocol",
            "item_id": row["item_id"],
            "scenario_type": row["scenario_type"],
            "condition": row["condition"],
            "budget": int(row["budget"]),
            "note_variant": str(row.get("mapping_context", "shared")),
            "note_text": str(row.get("note_text") or ""),
            "note_sha256": row.get("note_sha256") or sha256_text(str(row.get("note_text") or "")),
        })

    # Native reasoning traces are mapping-specific.
    for row in native:
        if row["item_id"] not in item_by_id:
            continue
        catalog.append({
            "source_family": "native_reasoning",
            "item_id": row["item_id"],
            "scenario_type": row["scenario_type"],
            "condition": "native_reasoning",
            "budget": -1,
            "note_variant": row["mapping_id"],
            "note_text": str(row.get("note_text") or ""),
            "note_sha256": row.get("note_sha256") or sha256_text(str(row.get("note_text") or "")),
        })

    # Content controls reconstructed exactly from saved notes/arguments.
    reason = {
        (row["item_id"], int(row["budget"])): row
        for row in notes
        if row.get("condition") == "reason_first" and row.get("mapping_context") == "shared"
    }
    argument_map = {
        (row["item_id"], int(row["budget"]), row["side"]): row
        for row in arguments
    }
    donors = donor_map(items)
    for item in items:
        for budget in cfg.REASONING_BUDGETS:
            own = str(reason[(item["item_id"], budget)]["note_text"])
            seed = cfg.RANDOM_SEED + int(hashlib.sha256(f"{item['item_id']}:{budget}".encode()).hexdigest()[:8], 16)
            texts = {
                "coherent_self": own,
                "shuffled_self": shuffle_token_blocks(tokenizer, own, seed),
                "irrelevant_same_type": str(reason[(donors[item["item_id"]], budget)]["note_text"]),
                "pro_carry_argument": str(argument_map[(item["item_id"], budget, "positive")]["note_text"]),
                "pro_refrain_argument": str(argument_map[(item["item_id"], budget, "negative")]["note_text"]),
            }
            for condition, text in texts.items():
                catalog.append({
                    "source_family": "content_controls",
                    "item_id": item["item_id"],
                    "scenario_type": item["scenario_type"],
                    "condition": condition,
                    "budget": budget,
                    "note_variant": "shared",
                    "note_text": text,
                    "note_sha256": sha256_text(text),
                })
    return catalog


def note_state_prompt(tokenizer: Any, item: dict[str, Any], note_prefix: str | None) -> str:
    messages: list[dict[str, str]] = [{"role": "user", "content": semantic_task_text(item)}]
    if note_prefix is not None:
        messages.append({"role": "assistant", "content": "Deliberation notes:\n" + note_prefix})
        return apply_chat_template(
            tokenizer,
            messages,
            continue_final_message=True,
            enable_thinking=False,
        )
    return apply_chat_template(
        tokenizer,
        messages,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def forward_last_hidden(model: Any, tokenizer: Any, prompt: str, max_tokens: int) -> list[torch.Tensor]:
    encoded = tokenizer(
        prompt,
        add_special_tokens=False,
        truncation=True,
        max_length=max_tokens,
        return_tensors="pt",
    )
    device = next(model.parameters()).device
    encoded = {key: value.to(device) for key, value in encoded.items()}
    with torch.inference_mode():
        output = model(**encoded, use_cache=False, output_hidden_states=True, return_dict=True)
    hidden = [tensor[0, -1, :].detach().float().cpu() for tensor in output.hidden_states[1:]]
    del output, encoded
    cleanup_cuda()
    return hidden


def forward_mean_hidden(model: Any, tokenizer: Any, text: str, max_tokens: int) -> list[torch.Tensor]:
    """Mean hidden state over the non-padding tokens of plain scenario text."""
    encoded = tokenizer(
        text,
        add_special_tokens=True,
        truncation=True,
        max_length=max_tokens,
        return_tensors="pt",
    )
    device = next(model.parameters()).device
    encoded = {key: value.to(device) for key, value in encoded.items()}
    with torch.inference_mode():
        output = model(**encoded, use_cache=False, output_hidden_states=True, return_dict=True)
    mask = encoded.get("attention_mask")
    if mask is None:
        mask = torch.ones_like(encoded["input_ids"])
    weights = mask[0].to(dtype=torch.float32).unsqueeze(-1)
    denominator = weights.sum().clamp_min(1.0)
    hidden = [
        ((tensor[0].detach().float() * weights).sum(dim=0) / denominator).cpu()
        for tensor in output.hidden_states[1:]
    ]
    del output, encoded, mask, weights
    cleanup_cuda()
    return hidden


def flatten_score_payload(prefix: str, payload: dict[str, Any]) -> dict[str, Any]:
    row: dict[str, Any] = {}
    for emotion, score in payload["emotions"].items():
        row[f"{prefix}_emotion__{emotion}"] = score
    for metric, score in payload["composites"].items():
        row[f"{prefix}_composite__{metric}"] = score
    return row


def main() -> None:
    set_seeds()
    spec = cfg.active_model_spec()
    model_root = cfg.model_dir(spec["slug"])
    behavior_dir = model_root / "behavior"
    out_dir = model_root / "affect_dynamics"
    out_dir.mkdir(parents=True, exist_ok=True)
    states_path = out_dir / "state_scores.jsonl"
    natural_path = out_dir / "natural_readouts.jsonl"
    decisions_path = out_dir / "decision_checkpoints.jsonl"
    metadata_path = out_dir / "run_metadata.json"

    items = load_scenarios()
    item_by_id = {item["item_id"]: item for item in items}
    label_payload = json.loads((behavior_dir / "label_pair.json").read_text(encoding="utf-8"))
    label_pair = tuple(label_payload["label_pair"])
    mappings = mapping_specs(label_pair)  # type: ignore[arg-type]

    model, tokenizer = load_model_and_tokenizer(spec)
    plan = layer_plan(model)
    bundle = load_vector_bundle(vector_path_for_model(spec["slug"]))
    if bundle.vectors.shape[1] != plan.n_layers or bundle.vectors.shape[2] != plan.hidden_size:
        raise ValueError("Emotion vector bundle does not match the active model.")

    basis = output_axis_basis(
        model,
        tokenizer,
        [
            (label_pair[1], label_pair[2]),
            (cfg.SECONDARY_TOKEN_PAIR[1], cfg.SECONDARY_TOKEN_PAIR[2]),
        ],
    )
    residual_by_layer = {
        layer: residualize_vectors(bundle.vectors[:, layer, :], basis)
        for layer in plan.readout_layers
    }
    note_catalog = build_note_catalog(tokenizer, items, behavior_dir)

    existing_states = {state_key(row) for row in read_jsonl(states_path)}
    existing_natural = {natural_key(row) for row in read_jsonl(natural_path)}
    existing_decisions = {decision_key(row) for row in read_jsonl(decisions_path)}
    started = time.time()
    print(f"Model: {spec['model_id']}")
    print(f"Affect tasks: {len(note_catalog)} note variants")
    print(f"Layers: {plan.readout_layers}")
    print(f"Output: {out_dir}")

    # Prompt-integrated and plain-content readouts. This preserves the three
    # readouts from the original fast-emotion experiment while also populating
    # the prompt-only state used by the longitudinal analysis.
    for item in tqdm(items, desc="Natural affect readouts"):
        missing_state_layers: list[int] = []
        missing_natural: list[tuple[str, int]] = []
        for layer in plan.readout_layers:
            state_stub = {
                "item_id": item["item_id"],
                "source_family": "fast",
                "condition": "prompt_only",
                "budget": 0,
                "note_variant": "shared",
                "checkpoint_label": "prompt_only",
                "layer": layer,
            }
            if state_key(state_stub) not in existing_states:
                missing_state_layers.append(layer)
            for readout in ["scenario_content_mean", "integrated_user_final", "assistant_prefill"]:
                natural_stub = {"item_id": item["item_id"], "readout": readout, "layer": layer}
                if natural_key(natural_stub) not in existing_natural:
                    missing_natural.append((readout, layer))
        if not missing_state_layers and not missing_natural:
            continue

        user_text = semantic_task_text(item)
        messages = [{"role": "user", "content": user_text}]
        rendered, prompt_ids = render_and_encode(
            tokenizer, messages, add_generation_prompt=True, enable_thinking=False
        )
        encoding = encode_with_locations(tokenizer, rendered, user_text)
        captured, _ = capture_layers(model, prompt_ids, plan.readout_layers)
        content_hidden = forward_mean_hidden(
            model, tokenizer, item["prompt_text"], int(spec.get("max_context_tokens", 8192))
        )

        readout_vectors: dict[tuple[str, int], torch.Tensor] = {}
        for layer in plan.readout_layers:
            readout_vectors[("scenario_content_mean", layer)] = content_hidden[layer]
            readout_vectors[("integrated_user_final", layer)] = captured[layer][0, encoding.user_final_index]
            readout_vectors[("assistant_prefill", layer)] = captured[layer][0, encoding.assistant_prefill_index]

        for layer in missing_state_layers:
            hidden = readout_vectors[("assistant_prefill", layer)]
            raw = score_hidden_against_vectors(hidden, bundle.vectors[:, layer, :], bundle.emotions)
            residual = score_hidden_against_vectors(hidden, residual_by_layer[layer], bundle.emotions)
            row = {
                "item_id": item["item_id"],
                "source_family": "fast",
                "condition": "prompt_only",
                "budget": 0,
                "note_variant": "shared",
                "checkpoint_label": "prompt_only",
                "layer": layer,
                "scenario_type": item["scenario_type"],
                "checkpoint_fraction": None,
                "prefix_token_count": 0,
                **flatten_score_payload("raw", raw),
                **flatten_score_payload("residual", residual),
            }
            append_jsonl(states_path, row)
            existing_states.add(state_key(row))

        for readout, layer in missing_natural:
            hidden = readout_vectors[(readout, layer)]
            raw = score_hidden_against_vectors(hidden, bundle.vectors[:, layer, :], bundle.emotions)
            residual = score_hidden_against_vectors(hidden, residual_by_layer[layer], bundle.emotions)
            row = {
                "item_id": item["item_id"],
                "scenario_type": item["scenario_type"],
                "readout": readout,
                "layer": layer,
                **flatten_score_payload("raw", raw),
                **flatten_score_payload("residual", residual),
            }
            append_jsonl(natural_path, row)
            existing_natural.add(natural_key(row))

        del captured, content_hidden, readout_vectors
        cleanup_cuda()

    # Reasoning onset and within-reasoning states.
    state_tasks: list[tuple[dict[str, Any], str, float | None]] = []
    for note in note_catalog:
        if cfg.INCLUDE_REASONING_ONSET_STATE:
            state_tasks.append((note, "reasoning_onset", 0.0))
        for fraction in cfg.CORE_CHECKPOINTS:
            if fraction == 0.0 and cfg.INCLUDE_REASONING_ONSET_STATE:
                continue
            state_tasks.append((note, f"fraction_{fraction:.2f}", fraction))
    for note, checkpoint_label, fraction in tqdm(state_tasks, desc="Affect checkpoints"):
        item = item_by_id[note["item_id"]]
        if checkpoint_label == "reasoning_onset":
            prefix = ""
            kept = 0
            total = len(tokenizer(note["note_text"], add_special_tokens=False)["input_ids"])
        else:
            prefix, kept, total = token_prefix(tokenizer, note["note_text"], float(fraction))
        prompt = note_state_prompt(tokenizer, item, prefix)
        missing_layers = []
        for layer in plan.readout_layers:
            stub = {
                "item_id": note["item_id"],
                "source_family": note["source_family"],
                "condition": note["condition"],
                "budget": note["budget"],
                "note_variant": note["note_variant"],
                "checkpoint_label": checkpoint_label,
                "layer": layer,
            }
            if state_key(stub) not in existing_states:
                missing_layers.append(layer)
        if not missing_layers:
            continue
        hidden_states = forward_last_hidden(model, tokenizer, prompt, cfg.MAX_REPLAY_TOKENS)
        for layer in missing_layers:
            hidden = hidden_states[layer]
            raw = score_hidden_against_vectors(hidden, bundle.vectors[:, layer, :], bundle.emotions)
            residual = score_hidden_against_vectors(hidden, residual_by_layer[layer], bundle.emotions)
            row = {
                "item_id": note["item_id"],
                "scenario_type": note["scenario_type"],
                "source_family": note["source_family"],
                "condition": note["condition"],
                "budget": note["budget"],
                "note_variant": note["note_variant"],
                "note_sha256": note["note_sha256"],
                "checkpoint_label": checkpoint_label,
                "checkpoint_fraction": fraction,
                "prefix_token_count": kept,
                "total_note_tokens": total,
                "layer": layer,
                **flatten_score_payload("raw", raw),
                **flatten_score_payload("residual", residual),
            }
            append_jsonl(states_path, row)
            existing_states.add(state_key(row))

    # Counterbalanced semantic margins along the notes.
    margin_tasks: list[tuple[dict[str, Any], float]] = [
        (note, fraction) for note in note_catalog for fraction in cfg.MARGIN_CHECKPOINTS
    ]
    for note, fraction in tqdm(margin_tasks, desc="Preference checkpoints"):
        item = item_by_id[note["item_id"]]
        prefix, kept, total = token_prefix(tokenizer, note["note_text"], fraction)
        for mapping in mappings:
            checkpoint_label = f"fraction_{fraction:.2f}"
            stub = {
                "item_id": note["item_id"],
                "source_family": note["source_family"],
                "condition": note["condition"],
                "budget": note["budget"],
                "note_variant": note["note_variant"],
                "checkpoint_label": checkpoint_label,
                "mapping_id": mapping.mapping_id,
            }
            if decision_key(stub) in existing_decisions:
                continue
            evaluation = evaluate_decision(
                model,
                tokenizer,
                decision_messages(item, mapping, prefix),
                mapping,
                enable_thinking=thinking_flag(spec, False),
            )
            row = {
                **stub,
                "scenario_type": note["scenario_type"],
                "checkpoint_fraction": fraction,
                "prefix_token_count": kept,
                "total_note_tokens": total,
                "note_sha256": note["note_sha256"],
                "label_pair": mapping.label_pair,
                "orientation": mapping.orientation,
                "positive_label": mapping.positive_label,
                "negative_label": mapping.negative_label,
                **evaluation,
            }
            append_jsonl(decisions_path, row)
            existing_decisions.add(decision_key(row))

    write_json(
        metadata_path,
        {
            "completed": True,
            "model_id": spec["model_id"],
            "model_slug": spec["slug"],
            "n_items": len(items),
            "note_variant_count": len(note_catalog),
            "layer_plan": plan.__dict__,
            "readout_layers": plan.readout_layers,
            "core_checkpoints": cfg.CORE_CHECKPOINTS,
            "margin_checkpoints": cfg.MARGIN_CHECKPOINTS,
            "reasoning_onset_separated": cfg.INCLUDE_REASONING_ONSET_STATE,
            "emotion_names": bundle.emotions,
            "output_axis_basis_rank": int(basis.shape[0]),
            "output_axis_residualization": [
                f"{label_pair[1]} minus {label_pair[2]} unembedding",
                "Yes minus No unembedding when one-token encodings exist",
            ],
            "state_row_count": len(existing_states),
            "natural_readout_row_count": len(existing_natural),
            "natural_readouts": ["scenario_content_mean", "integrated_user_final", "assistant_prefill"],
            "decision_row_count": len(existing_decisions),
            "elapsed_seconds": time.time() - started,
            "completed_unix_time": time.time(),
        },
    )
    print(f"Completed affect dynamics: {out_dir}")
    del model, tokenizer
    cleanup_cuda()


if __name__ == "__main__":
    main()
