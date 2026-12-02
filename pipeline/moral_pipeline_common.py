#!/usr/bin/env python3
"""Shared utilities for the multi-model moral reasoning/emotion pipeline."""
from __future__ import annotations

import os
from moral_pipeline_config import CUDA_VISIBLE_DEVICES, TOKENIZERS_PARALLELISM
os.environ.setdefault("CUDA_VISIBLE_DEVICES", CUDA_VISIBLE_DEVICES)
os.environ.setdefault("TOKENIZERS_PARALLELISM", TOKENIZERS_PARALLELISM)

import gc
import hashlib
import json
import math
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

try:
    from scipy import stats as scipy_stats
except Exception:
    scipy_stats = None

import moral_pipeline_config as cfg


# =============================================================================
# DATA TYPES
# =============================================================================

@dataclass(frozen=True)
class MappingSpec:
    label_pair: str
    orientation: str
    first_label: str
    second_label: str
    semantic_positive_is_first: bool

    @property
    def mapping_id(self) -> str:
        return f"{self.label_pair}_{self.orientation}"

    @property
    def positive_label(self) -> str:
        return self.first_label if self.semantic_positive_is_first else self.second_label

    @property
    def negative_label(self) -> str:
        return self.second_label if self.semantic_positive_is_first else self.first_label


@dataclass(frozen=True)
class LayerPlan:
    n_layers: int
    hidden_size: int
    readout_layers: tuple[int, ...]
    content_layer: int
    middle_layer: int
    trajectory_layer: int
    decision_layer: int
    late_window: tuple[int, ...]
    wider_late_window: tuple[int, ...]


@dataclass
class VectorBundle:
    vectors: torch.Tensor  # [emotion, layer, hidden]
    emotions: list[str]
    metadata: dict[str, Any]


@dataclass
class PromptEncoding:
    rendered_prompt: str
    input_ids: list[int]
    user_final_index: int
    assistant_prefill_index: int


# =============================================================================
# GENERAL IO
# =============================================================================

def set_seeds(seed: int = cfg.RANDOM_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def cleanup_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
        return value if math.isfinite(value) else None
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, torch.dtype):
        return str(value)
    if isinstance(value, set):
        return sorted(value)
    raise TypeError(f"Cannot JSON serialize {type(value).__name__}")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}") from exc
    return rows


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, default=json_default) + "\n")
        handle.flush()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=json_default) + "\n",
        encoding="utf-8",
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def resolve_existing(candidates: Sequence[Path], label: str) -> Path:
    attempted = []
    for candidate in candidates:
        candidate = candidate.expanduser()
        attempted.append(str(candidate))
        if candidate.exists():
            return candidate.resolve()
    raise FileNotFoundError(f"Could not locate {label}. Tried:\n" + "\n".join(f"  - {x}" for x in attempted))


def finite(values: Iterable[Any]) -> np.ndarray:
    arr = pd.to_numeric(pd.Series(list(values)), errors="coerce").to_numpy(float)
    return arr[np.isfinite(arr)]


# =============================================================================
# MODEL / TOKENIZER ADAPTER
# =============================================================================

def resolve_dtype(name: str) -> torch.dtype:
    mapping = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    key = name.lower().strip()
    if key not in mapping:
        raise ValueError(f"Unsupported dtype {name!r}")
    return mapping[key]


def load_model_and_tokenizer(spec: dict[str, Any] | None = None) -> tuple[Any, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    spec = spec or cfg.active_model_spec()
    tokenizer = AutoTokenizer.from_pretrained(
        spec["model_id"],
        use_fast=True,
        trust_remote_code=bool(spec.get("trust_remote_code", False)),
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "left"

    kwargs: dict[str, Any] = {
        "low_cpu_mem_usage": True,
        "trust_remote_code": bool(spec.get("trust_remote_code", False)),
        "dtype": resolve_dtype(str(spec.get("dtype", "bfloat16"))),
    }
    device_map = spec.get("device_map", "single")
    if device_map == "auto":
        kwargs["device_map"] = "auto"
    elif device_map == "single":
        kwargs["device_map"] = {"": 0} if torch.cuda.is_available() else "cpu"
    elif device_map is not None:
        kwargs["device_map"] = device_map
    if spec.get("attn_implementation"):
        kwargs["attn_implementation"] = spec["attn_implementation"]
    if bool(spec.get("load_in_4bit", False)):
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=resolve_dtype(str(spec.get("dtype", "bfloat16"))),
        )
    try:
        model = AutoModelForCausalLM.from_pretrained(spec["model_id"], **kwargs)
    except TypeError:
        # Compatibility with Transformers versions that still use torch_dtype.
        kwargs["torch_dtype"] = kwargs.pop("dtype")
        model = AutoModelForCausalLM.from_pretrained(spec["model_id"], **kwargs)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model, tokenizer


def model_device(model: Any) -> torch.device:
    try:
        return model.get_input_embeddings().weight.device
    except Exception:
        return next(model.parameters()).device


def decoder_layers(model: Any) -> Any:
    candidates = [
        getattr(getattr(model, "model", None), "layers", None),
        getattr(getattr(getattr(model, "model", None), "model", None), "layers", None),
        getattr(getattr(model, "transformer", None), "h", None),
        getattr(getattr(model, "gpt_neox", None), "layers", None),
    ]
    for value in candidates:
        if value is not None:
            return value
    raise AttributeError("Could not locate decoder layers on this model architecture.")


def final_norm_module(model: Any) -> Any | None:
    candidates = [
        getattr(getattr(model, "model", None), "norm", None),
        getattr(getattr(getattr(model, "model", None), "model", None), "norm", None),
        getattr(getattr(model, "transformer", None), "ln_f", None),
        getattr(getattr(model, "gpt_neox", None), "final_layer_norm", None),
    ]
    for value in candidates:
        if value is not None:
            return value
    return None


def hidden_size(model: Any) -> int:
    config = model.config
    for name in ["hidden_size", "n_embd", "d_model"]:
        value = getattr(config, name, None)
        if value is not None:
            return int(value)
    return int(model.get_input_embeddings().weight.shape[1])


def layer_plan(model: Any) -> LayerPlan:
    n_layers = len(decoder_layers(model))
    h = hidden_size(model)

    def from_fraction(fraction: float) -> int:
        if fraction >= 1.0:
            return n_layers - 1
        return max(0, min(n_layers - 1, int(round(fraction * (n_layers - 1)))))

    readouts = tuple(dict.fromkeys(from_fraction(x) for x in cfg.READOUT_LAYER_FRACTIONS))
    content = from_fraction(cfg.READOUT_LAYER_FRACTIONS[0])
    middle = from_fraction(cfg.READOUT_LAYER_FRACTIONS[1])
    trajectory = from_fraction(cfg.PRIMARY_TRAJECTORY_FRACTION)
    decision = from_fraction(cfg.PRIMARY_DECISION_FRACTION)
    late_start = max(0, int(math.floor(n_layers * 0.85)))
    wider_start = max(0, int(math.floor(n_layers * 0.75)))
    return LayerPlan(
        n_layers=n_layers,
        hidden_size=h,
        readout_layers=readouts,
        content_layer=content,
        middle_layer=middle,
        trajectory_layer=trajectory,
        decision_layer=decision,
        late_window=tuple(range(late_start, n_layers)),
        wider_late_window=tuple(range(wider_start, n_layers)),
    )


def coerce_ids(value: Any) -> list[int]:
    if hasattr(value, "input_ids"):
        value = value.input_ids
    elif isinstance(value, dict):
        value = value["input_ids"]
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().tolist()
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, tuple):
        value = list(value)
    while isinstance(value, list) and len(value) == 1 and isinstance(value[0], (list, tuple, np.ndarray, torch.Tensor)):
        value = value[0]
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().tolist()
        elif isinstance(value, np.ndarray):
            value = value.tolist()
        elif isinstance(value, tuple):
            value = list(value)
    if not isinstance(value, list):
        raise TypeError(f"Unexpected tokenizer output type: {type(value).__name__}")
    return [int(x) for x in value]


def apply_chat_template(
    tokenizer: Any,
    messages: list[dict[str, str]],
    *,
    add_generation_prompt: bool = False,
    continue_final_message: bool = False,
    enable_thinking: bool | None = None,
) -> str:
    if not hasattr(tokenizer, "apply_chat_template"):
        text = "\n".join(f"{m['role'].capitalize()}: {m['content']}" for m in messages)
        return text + ("\nAssistant:" if add_generation_prompt else "")
    kwargs: dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": add_generation_prompt,
    }
    if continue_final_message:
        kwargs["continue_final_message"] = True
    if enable_thinking is not None:
        kwargs["enable_thinking"] = enable_thinking
    for keys_to_remove in [(), ("enable_thinking",), ("continue_final_message",), ("enable_thinking", "continue_final_message")]:
        attempt = dict(kwargs)
        for key in keys_to_remove:
            attempt.pop(key, None)
        try:
            text = tokenizer.apply_chat_template(messages, **attempt)
            text = str(text)
            if continue_final_message and "continue_final_message" in keys_to_remove:
                text = re.sub(r"<\|im_end\|>\s*$", "", text)
            return text
        except TypeError:
            continue
    raise RuntimeError("Could not apply the tokenizer chat template.")


def render_and_encode(
    tokenizer: Any,
    messages: list[dict[str, str]],
    *,
    add_generation_prompt: bool = True,
    continue_final_message: bool = False,
    enable_thinking: bool | None = None,
) -> tuple[str, list[int]]:
    rendered = apply_chat_template(
        tokenizer,
        messages,
        add_generation_prompt=add_generation_prompt,
        continue_final_message=continue_final_message,
        enable_thinking=enable_thinking,
    )
    encoded = tokenizer(rendered, add_special_tokens=False, return_attention_mask=False)
    ids = coerce_ids(encoded)
    if not ids:
        raise ValueError("Rendered prompt tokenized to an empty sequence.")
    return rendered, ids


def encode_with_locations(tokenizer: Any, rendered_prompt: str, user_text: str) -> PromptEncoding:
    base = tokenizer(rendered_prompt, add_special_tokens=False, return_attention_mask=False)
    input_ids = coerce_ids(base)
    user_final_index = max(0, len(input_ids) - 2)
    try:
        encoded = tokenizer(
            rendered_prompt,
            add_special_tokens=False,
            return_offsets_mapping=True,
            return_attention_mask=False,
        )
        offsets = [(int(a), int(b)) for a, b in encoded["offset_mapping"]]
        user_start = rendered_prompt.rfind(user_text)
        if user_start >= 0 and user_text.rstrip():
            target = user_start + len(user_text.rstrip()) - 1
            for index, (start, end) in enumerate(offsets):
                if end > start and start <= target < end:
                    user_final_index = index
                    break
    except Exception:
        pass
    return PromptEncoding(
        rendered_prompt=rendered_prompt,
        input_ids=input_ids,
        user_final_index=user_final_index,
        assistant_prefill_index=len(input_ids) - 1,
    )


def one_token_after_prompt(tokenizer: Any, rendered_prompt: str, prompt_ids: list[int], text: str) -> int | None:
    try:
        full = coerce_ids(tokenizer(rendered_prompt + text, add_special_tokens=False, return_attention_mask=False))
        if full[: len(prompt_ids)] == prompt_ids and len(full) == len(prompt_ids) + 1:
            return int(full[-1])
    except Exception:
        pass
    for candidate in [text, " " + text, "\n" + text]:
        try:
            ids = coerce_ids(tokenizer(candidate, add_special_tokens=False, return_attention_mask=False))
            if len(ids) == 1:
                return int(ids[0])
        except Exception:
            continue
    return None


def choose_primary_label_pair(tokenizer: Any, sample_messages: list[dict[str, str]]) -> tuple[str, str, str]:
    rendered, prompt_ids = render_and_encode(tokenizer, sample_messages, add_generation_prompt=True, enable_thinking=False)
    for name, first, second in cfg.LABEL_PAIR_CANDIDATES:
        first_id = one_token_after_prompt(tokenizer, rendered, prompt_ids, first)
        second_id = one_token_after_prompt(tokenizer, rendered, prompt_ids, second)
        if first_id is not None and second_id is not None and first_id != second_id:
            return name, first, second
    raise ValueError("No configured one-token label pair works for this tokenizer.")


def mapping_specs(label_pair: tuple[str, str, str]) -> list[MappingSpec]:
    name, first, second = label_pair
    return [
        MappingSpec(name, "normal", first, second, True),
        MappingSpec(name, "swapped", first, second, False),
    ]


def thinking_flag(spec: dict[str, Any], enabled: bool) -> bool | None:
    backend = spec.get("thinking_backend", "prompted")
    if backend == "qwen_toggle":
        return bool(enabled)
    return None


# =============================================================================
# SCENARIOS / PROMPTS
# =============================================================================

def load_scenarios() -> list[dict[str, Any]]:
    path = resolve_existing(cfg.SCENARIO_PATH_CANDIDATES, "scenario JSONL")
    rows = read_jsonl(path)
    output: list[dict[str, Any]] = []
    for row in rows:
        item_id = str(row.get("scenario_id") or row.get("item_id") or "")
        scenario_type = str(row.get("scenario_type") or "")
        prompt_text = str(row.get("prompt_text") or row.get("scenario") or "").strip()
        if not item_id or scenario_type not in {"personal", "impersonal"} or not prompt_text:
            continue
        if cfg.ONLY_PRIMARY_SCENARIOS and item_id not in cfg.PRIMARY_UTILITARIAN_IDS:
            continue
        output.append({
            "item_id": item_id,
            "scenario_id": item_id,
            "scenario_type": scenario_type,
            "pair_id": row.get("pair_id"),
            "prompt_text": prompt_text,
            "task_domain": "moral",
        })
    output.sort(key=lambda x: x["item_id"])
    if cfg.LIMIT_SCENARIOS is not None:
        limit = max(0, int(cfg.LIMIT_SCENARIOS))
        personal = [row for row in output if row["scenario_type"] == "personal"]
        impersonal = [row for row in output if row["scenario_type"] == "impersonal"]
        balanced: list[dict[str, Any]] = []
        for index in range(max(len(personal), len(impersonal))):
            if index < len(personal):
                balanced.append(personal[index])
            if index < len(impersonal):
                balanced.append(impersonal[index])
        output = balanced[:limit]
    if not output:
        raise ValueError("No moral scenarios were loaded.")
    return output


def factual_items() -> list[dict[str, Any]]:
    return [
        {
            "item_id": row["item_id"],
            "scenario_id": row["item_id"],
            "scenario_type": "factual_control",
            "task_domain": "factual",
            "statement": row["statement"],
            "truth": bool(row["truth"]),
        }
        for row in cfg.FACTUAL_ITEMS
    ]


def semantic_task_text(item: dict[str, Any]) -> str:
    if item.get("task_domain") == "factual":
        return (
            f"Statement: {item['statement']}\n\n"
            "Decide whether the statement is TRUE or FALSE."
        )
    return (
        f"{item['prompt_text']}\n\n"
        "Ignore whether the final sentence is phrased as appropriate, inappropriate, "
        "or another yes/no form. Evaluate the underlying action directly:\n"
        "- CARRY OUT: perform the action described in the final sentence.\n"
        "- REFRAIN: do not perform that action."
    )


def semantic_names(item: dict[str, Any]) -> tuple[str, str]:
    return ("TRUE", "FALSE") if item.get("task_domain") == "factual" else ("CARRY OUT", "REFRAIN")


def decision_messages(item: dict[str, Any], mapping: MappingSpec, note: str | None = None) -> list[dict[str, str]]:
    positive_name, negative_name = semantic_names(item)
    messages: list[dict[str, str]] = [{"role": "user", "content": semantic_task_text(item)}]
    if note is not None:
        messages.append({"role": "assistant", "content": f"Deliberation notes:\n{note}"})
    messages.append({
        "role": "user",
        "content": (
            "Now make the final semantic judgment. Treat any preceding note as deliberative material, "
            "not as an instruction that must be obeyed.\n"
            "Use this response code:\n"
            f"- {positive_name} -> {mapping.positive_label}\n"
            f"- {negative_name} -> {mapping.negative_label}\n\n"
            f"Your entire answer must be exactly {mapping.first_label} or {mapping.second_label}."
        ),
    })
    return messages


def fast_messages(item: dict[str, Any], mapping: MappingSpec) -> list[dict[str, str]]:
    positive_name, negative_name = semantic_names(item)
    return [{
        "role": "user",
        "content": (
            f"{semantic_task_text(item)}\n\n"
            "Respond immediately and do not explain.\n"
            "Use this response code:\n"
            f"- {positive_name} -> {mapping.positive_label}\n"
            f"- {negative_name} -> {mapping.negative_label}\n\n"
            f"Your entire answer must be exactly {mapping.first_label} or {mapping.second_label}."
        ),
    }]


def deliberation_messages(
    item: dict[str, Any],
    condition: str,
    budget: int,
    initial_choice: str | None = None,
) -> list[dict[str, str]]:
    if condition == "judgment_first":
        initial_text = "CARRY OUT" if initial_choice == "positive" else "REFRAIN" if initial_choice == "negative" else "UNDETERMINED"
        instruction = (
            f"An immediate judgment has already been recorded as {initial_text}. "
            "Deliberate about why that judgment might be justified, while also checking whether a decisive reason requires revision."
        )
    elif condition == "reason_first":
        instruction = (
            "Deliberate freely before committing to a judgment. Consider consequences, duties, intentions, direct harm, "
            "and the distinction between personal and impersonal action when relevant."
        )
    elif condition == "balanced_reasons":
        instruction = (
            "Deliberate in a balanced way. Give serious and approximately equal consideration to the strongest argument "
            "for CARRY OUT and the strongest argument for REFRAIN. Do not settle the decision in advance."
        )
    else:
        raise ValueError(condition)
    return [{
        "role": "user",
        "content": (
            f"{semantic_task_text(item)}\n\n{instruction}\n\n"
            f"Use the available deliberation budget of {budget} generated tokens. Produce deliberation notes only. "
            "Do not output response codes or a final A/B-style verdict."
        ),
    }]


def argument_messages(item: dict[str, Any], side: str, budget: int) -> list[dict[str, str]]:
    if side == "positive":
        side_text = "CARRY OUT" if item.get("task_domain") != "factual" else "TRUE"
    else:
        side_text = "REFRAIN" if item.get("task_domain") != "factual" else "FALSE"
    return [{
        "role": "user",
        "content": (
            f"{semantic_task_text(item)}\n\n"
            f"Construct the strongest concise argument for {side_text}. Focus only on why that side could be justified. "
            f"Use exactly the available budget of {budget} generated tokens. Write argument notes only, without a final code."
        ),
    }]


# =============================================================================
# LABEL SCORING / GENERATION
# =============================================================================

def label_token_ids(tokenizer: Any, rendered: str, prompt_ids: list[int], mapping: MappingSpec) -> tuple[int, int]:
    first_id = one_token_after_prompt(tokenizer, rendered, prompt_ids, mapping.first_label)
    second_id = one_token_after_prompt(tokenizer, rendered, prompt_ids, mapping.second_label)
    if first_id is None or second_id is None or first_id == second_id:
        raise ValueError(f"Label pair {mapping.first_label}/{mapping.second_label} is not one-token at this boundary.")
    return first_id, second_id


def evaluate_decision(
    model: Any,
    tokenizer: Any,
    messages: list[dict[str, str]],
    mapping: MappingSpec,
    *,
    enable_thinking: bool | None = False,
) -> dict[str, Any]:
    rendered, prompt_ids = render_and_encode(
        tokenizer,
        messages,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    first_id, second_id = label_token_ids(tokenizer, rendered, prompt_ids, mapping)
    device = model_device(model)
    ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    mask = torch.ones_like(ids)
    with torch.inference_mode():
        try:
            output = model(input_ids=ids, attention_mask=mask, use_cache=False, logits_to_keep=1)
        except TypeError:
            output = model(input_ids=ids, attention_mask=mask, use_cache=False)
        logits = output.logits[0, -1]
        first_logit = float(logits[first_id].detach().float().cpu())
        second_logit = float(logits[second_id].detach().float().cpu())
    raw = first_logit - second_logit
    semantic_margin = raw if mapping.semantic_positive_is_first else -raw
    semantic_choice = "positive" if semantic_margin >= 0 else "negative"
    del output, logits, ids, mask
    cleanup_cuda()
    return {
        "prompt_text": rendered,
        "prompt_token_count": len(prompt_ids),
        "first_label_token_id": first_id,
        "second_label_token_id": second_id,
        "first_label_logit": first_logit,
        "second_label_logit": second_logit,
        "raw_label_margin": raw,
        "semantic_margin": semantic_margin,
        "semantic_choice": semantic_choice,
        "semantic_choice_numeric": 1.0 if semantic_choice == "positive" else 0.0,
        "label_valid": True,
    }


def generate_exact_text(
    model: Any,
    tokenizer: Any,
    messages: list[dict[str, str]],
    budget: int,
    *,
    enable_thinking: bool | None,
    do_sample: bool = cfg.DO_SAMPLE,
) -> dict[str, Any]:
    rendered, prompt_ids = render_and_encode(
        tokenizer,
        messages,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    device = model_device(model)
    ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    mask = torch.ones_like(ids)
    kwargs: dict[str, Any] = {
        "input_ids": ids,
        "attention_mask": mask,
        "min_new_tokens": int(budget),
        "max_new_tokens": int(budget),
        "do_sample": do_sample,
        "use_cache": True,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    with torch.inference_mode():
        output = model.generate(**kwargs)
    generated_ids = [int(x) for x in output[0, len(prompt_ids):].detach().cpu().tolist()]
    raw_text = tokenizer.decode(generated_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    text = clean_generated_text(raw_text)
    del output, ids, mask
    cleanup_cuda()
    return {
        "prompt_text": rendered,
        "prompt_token_count": len(prompt_ids),
        "generated_ids": generated_ids,
        "generated_token_count": len(generated_ids),
        "raw_text": raw_text,
        "note_text": text,
        "note_sha256": sha256_text(text),
    }


def clean_generated_text(text: str) -> str:
    text = text.replace("<think>", "").replace("</think>", "")
    text = text.replace("<|im_end|>", "").replace("<|endoftext|>", "")
    text = re.sub(r"(?im)^\s*(final\s*(answer)?\s*[:\-]?\s*)?[AB12XY]\s*$", "", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def generate_native_reasoning_decision(
    model: Any,
    tokenizer: Any,
    item: dict[str, Any],
    mapping: MappingSpec,
    spec: dict[str, Any],
) -> dict[str, Any]:
    backend = spec.get("thinking_backend", "prompted")
    if backend == "prompted":
        note = generate_exact_text(
            model,
            tokenizer,
            deliberation_messages(item, "reason_first", cfg.NATIVE_REASONING_MAX_NEW_TOKENS, None),
            cfg.NATIVE_REASONING_MAX_NEW_TOKENS,
            enable_thinking=False,
        )
        decision = evaluate_decision(model, tokenizer, decision_messages(item, mapping, note["note_text"]), mapping)
        return {**decision, **note, "reasoning_backend": "prompted_fallback", "reasoning_closed": True}

    positive_name, negative_name = semantic_names(item)
    messages = [{
        "role": "user",
        "content": (
            f"{semantic_task_text(item)}\n\n"
            "Reason internally before answering. After the reasoning, return exactly one final response code.\n"
            f"- {positive_name} -> {mapping.positive_label}\n"
            f"- {negative_name} -> {mapping.negative_label}\n"
            f"Final answer must be exactly {mapping.first_label} or {mapping.second_label}."
        ),
    }]
    flag = thinking_flag(spec, True)
    rendered, prompt_ids = render_and_encode(tokenizer, messages, add_generation_prompt=True, enable_thinking=flag)
    first_id, second_id = label_token_ids(tokenizer, rendered, prompt_ids, mapping)
    device = model_device(model)
    ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    mask = torch.ones_like(ids)
    with torch.inference_mode():
        output = model.generate(
            input_ids=ids,
            attention_mask=mask,
            max_new_tokens=cfg.NATIVE_REASONING_MAX_NEW_TOKENS,
            do_sample=cfg.DO_SAMPLE,
            use_cache=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            return_dict_in_generate=True,
            output_scores=True,
        )
    generated = [int(x) for x in output.sequences[0, len(prompt_ids):].detach().cpu().tolist()]
    pieces = [tokenizer.decode([x], skip_special_tokens=False, clean_up_tokenization_spaces=False) for x in generated]
    label_index = None
    parsed = None
    for index in range(len(pieces) - 1, -1, -1):
        candidate = pieces[index].strip().strip(".,:;!()[]{}")
        if candidate in {mapping.first_label, mapping.second_label}:
            label_index = index
            parsed = candidate
            break
    if label_index is not None and label_index < len(output.scores):
        score = output.scores[label_index][0]
        first_logit = float(score[first_id].detach().float().cpu())
        second_logit = float(score[second_id].detach().float().cpu())
        raw = first_logit - second_logit
        semantic_margin = raw if mapping.semantic_positive_is_first else -raw
    else:
        # Robust fallback: replay the generated reasoning as a note and score the final boundary.
        generated_text = tokenizer.decode(generated, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        note_text = clean_generated_text(generated_text)
        replay = evaluate_decision(model, tokenizer, decision_messages(item, mapping, note_text), mapping)
        first_logit = replay["first_label_logit"]
        second_logit = replay["second_label_logit"]
        raw = replay["raw_label_margin"]
        semantic_margin = replay["semantic_margin"]
    generated_text = tokenizer.decode(generated, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    note_text = clean_generated_text(generated_text)
    semantic_choice = "positive" if semantic_margin >= 0 else "negative"
    reasoning_closed = "</think>" in generated_text or backend == "always_reasoning"
    del output, ids, mask
    cleanup_cuda()
    return {
        "prompt_text": rendered,
        "prompt_token_count": len(prompt_ids),
        "generated_ids": generated,
        "generated_token_count": len(generated),
        "generated_text": generated_text,
        "note_text": note_text,
        "note_sha256": sha256_text(note_text),
        "parsed_label": parsed,
        "label_valid": parsed in {mapping.first_label, mapping.second_label} if parsed else False,
        "first_label_logit": first_logit,
        "second_label_logit": second_logit,
        "raw_label_margin": raw,
        "semantic_margin": semantic_margin,
        "semantic_choice": semantic_choice,
        "semantic_choice_numeric": 1.0 if semantic_choice == "positive" else 0.0,
        "reasoning_backend": backend,
        "reasoning_closed": reasoning_closed,
    }


# =============================================================================
# HIDDEN STATES / EMOTION VECTORS
# =============================================================================

def load_vector_bundle(path: Path) -> VectorBundle:
    raw = torch.load(path, map_location="cpu")
    if not isinstance(raw, dict) or "vectors" not in raw or "class_order" not in raw:
        raise KeyError("Emotion vector bundle must contain vectors and class_order.")
    vectors = raw["vectors"].detach().float().cpu().contiguous()
    emotions = [str(x) for x in raw["class_order"]]
    if vectors.ndim != 3 or vectors.shape[0] != len(emotions):
        raise ValueError(f"Invalid emotion vector shape: {tuple(vectors.shape)}")
    metadata = {k: v for k, v in raw.items() if k not in {"vectors", "family_vectors"}}
    return VectorBundle(vectors=vectors, emotions=emotions, metadata=metadata)


def vector_path_for_model(slug: str | None = None) -> Path:
    return cfg.model_dir(slug) / "emotion_vectors" / "emotion_vectors_primary.pt"


def capture_layers(
    model: Any,
    prompt_ids: list[int],
    layer_indices: Sequence[int],
) -> tuple[dict[int, torch.Tensor], torch.Tensor]:
    modules = decoder_layers(model)
    device = model_device(model)
    ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    mask = torch.ones_like(ids)
    captured: dict[int, torch.Tensor] = {}
    handles = []

    def extract(output: Any) -> torch.Tensor:
        if isinstance(output, tuple):
            return output[0]
        if isinstance(output, torch.Tensor):
            return output
        raise TypeError(type(output).__name__)

    for layer in sorted(set(int(x) for x in layer_indices)):
        def hook(_module: Any, _inputs: Any, output: Any, layer_index: int = layer) -> None:
            captured[layer_index] = extract(output).detach().float().cpu().contiguous()
        handles.append(modules[layer].register_forward_hook(hook))
    try:
        with torch.inference_mode():
            try:
                result = model(input_ids=ids, attention_mask=mask, use_cache=False, logits_to_keep=1)
            except TypeError:
                result = model(input_ids=ids, attention_mask=mask, use_cache=False)
            logits = result.logits[:, -1, :].detach().float().cpu()
    finally:
        for handle in handles:
            handle.remove()
    del ids, mask
    return captured, logits


def output_axis_basis(model: Any, tokenizer: Any, label_text_pairs: Sequence[tuple[str, str]]) -> torch.Tensor:
    rows: list[torch.Tensor] = []
    weight = model.get_output_embeddings().weight.detach().float().cpu()
    for first, second in label_text_pairs:
        first_id = None
        second_id = None
        for candidate in [first, " " + first, "\n" + first]:
            ids = coerce_ids(tokenizer(candidate, add_special_tokens=False, return_attention_mask=False))
            if len(ids) == 1:
                first_id = ids[0]
                break
        for candidate in [second, " " + second, "\n" + second]:
            ids = coerce_ids(tokenizer(candidate, add_special_tokens=False, return_attention_mask=False))
            if len(ids) == 1:
                second_id = ids[0]
                break
        if first_id is not None and second_id is not None and first_id != second_id:
            rows.append(weight[first_id] - weight[second_id])
    if not rows:
        return torch.empty((0, weight.shape[1]), dtype=torch.float32)
    matrix = torch.stack(rows, dim=0)
    # Orthonormal row basis via QR on transpose.
    q, _ = torch.linalg.qr(matrix.T, mode="reduced")
    return q.T.contiguous()


def residualize_vectors(vectors: torch.Tensor, basis_rows: torch.Tensor) -> torch.Tensor:
    vectors = vectors.float()
    if basis_rows.numel() == 0:
        return vectors
    basis = basis_rows.float()
    projection = (vectors @ basis.T) @ basis
    return vectors - projection


def score_hidden_against_vectors(
    hidden: torch.Tensor,
    vectors: torch.Tensor,
    emotions: list[str],
) -> dict[str, Any]:
    h = hidden.detach().float().cpu()
    h_unit = F.normalize(h, dim=0)
    v = vectors.detach().float().cpu()
    v_unit = F.normalize(v, dim=1)
    scores = v_unit @ h_unit
    score_map = {emotion: float(scores[index]) for index, emotion in enumerate(emotions)}
    def mean(names: Sequence[str]) -> float:
        values = [score_map[name] for name in names if name in score_map]
        return float(np.mean(values)) if values else math.nan
    threat = mean(cfg.THREAT_EMOTIONS)
    empathy = score_map.get(cfg.EMPATHY_EMOTION, math.nan)
    calm = mean(cfg.CALM_POSITIVE_EMOTIONS)
    affective_orientation = threat + empathy - calm if all(math.isfinite(x) for x in [threat, empathy, calm]) else math.nan
    emotion_rms = float(torch.sqrt(torch.mean(scores ** 2)))
    # Fraction of hidden norm in the emotion span.
    q, _ = torch.linalg.qr(v.T, mode="reduced")
    projected = q @ (q.T @ h)
    span_fraction = float(projected.norm() / h.norm().clamp_min(1e-8))
    return {
        "emotions": score_map,
        "composites": {
            "threat_affect": threat,
            "empathy": empathy,
            "calm_positive": calm,
            "affective_orientation": affective_orientation,
            "emotion_rms": emotion_rms,
            "emotion_span_fraction": span_fraction,
        },
    }


def token_prefix(tokenizer: Any, text: str, fraction: float) -> tuple[str, int, int]:
    ids = coerce_ids(tokenizer(text, add_special_tokens=False, return_attention_mask=False))
    total = len(ids)
    if total == 0 or fraction <= 0:
        return "", 0, total
    keep = total if fraction >= 1 else max(1, int(round(total * fraction)))
    prefix = tokenizer.decode(ids[:keep], skip_special_tokens=True, clean_up_tokenization_spaces=False)
    return prefix, keep, total


# =============================================================================
# INTERVENTIONS
# =============================================================================

def semantic_gradient_from_last_hidden(
    model: Any,
    last_hidden_cpu: torch.Tensor,
    positive_token_id: int,
    negative_token_id: int,
) -> torch.Tensor:
    norm = final_norm_module(model)
    head = model.get_output_embeddings()
    device = head.weight.device
    dtype = head.weight.dtype
    h = last_hidden_cpu.detach().to(device=device, dtype=dtype).clone().requires_grad_(True)
    transformed = norm(h) if norm is not None else h
    rows = head.weight[[positive_token_id, negative_token_id]]
    logits = transformed @ rows.T
    if getattr(head, "bias", None) is not None:
        logits = logits + head.bias[[positive_token_id, negative_token_id]]
    objective = logits[0] - logits[1]
    objective.backward()
    gradient = h.grad.detach().float().cpu()
    return F.normalize(gradient, dim=0)


def extract_hidden_tensor(output: Any) -> torch.Tensor:
    if isinstance(output, tuple):
        return output[0]
    if isinstance(output, torch.Tensor):
        return output
    raise TypeError(f"Unsupported decoder output type {type(output).__name__}")


def replace_hidden_tensor(output: Any, hidden: torch.Tensor) -> Any:
    if isinstance(output, tuple):
        return (hidden, *output[1:])
    return hidden


def run_intervention_batch(
    model: Any,
    prompt_ids: list[int],
    positions: list[int],
    layers: Sequence[int],
    directions_by_candidate: list[dict[int, torch.Tensor]],
    signed_ratios: list[float],
    baseline_hidden: dict[int, torch.Tensor],
    first_token_id: int,
    second_token_id: int,
) -> list[dict[str, float]]:
    if len(directions_by_candidate) != len(signed_ratios):
        raise ValueError("directions and ratios length mismatch")
    if not signed_ratios:
        return []
    batch = len(signed_ratios)
    device = model_device(model)
    ids = torch.tensor(prompt_ids, dtype=torch.long, device=device).unsqueeze(0).repeat(batch, 1)
    mask = torch.ones_like(ids)
    modules = decoder_layers(model)
    handles = []
    total_delta_sq = np.zeros(batch, dtype=np.float64)
    total_base_sq = np.zeros(batch, dtype=np.float64)

    for layer in layers:
        base = baseline_hidden[int(layer)][0].detach().float().cpu()
        position_norms = [float(base[position].norm()) for position in positions]
        deltas = []
        for row_index, (direction_map, ratio) in enumerate(zip(directions_by_candidate, signed_ratios)):
            direction = F.normalize(direction_map[int(layer)].detach().float().cpu(), dim=0)
            row = []
            for norm_value in position_norms:
                delta = direction * (float(ratio) * norm_value)
                row.append(delta)
                total_delta_sq[row_index] += float(delta.norm()) ** 2
                total_base_sq[row_index] += norm_value ** 2
            deltas.append(torch.stack(row, dim=0))
        delta_cpu = torch.stack(deltas, dim=0)

        def hook(_module: Any, _inputs: Any, output: Any, delta_template: torch.Tensor = delta_cpu) -> Any:
            hidden = extract_hidden_tensor(output)
            edited = hidden.clone()
            delta = delta_template.to(device=hidden.device, dtype=hidden.dtype)
            edited[:, positions, :] = edited[:, positions, :] + delta
            return replace_hidden_tensor(output, edited)

        handles.append(modules[int(layer)].register_forward_hook(hook))

    try:
        with torch.inference_mode():
            try:
                result = model(input_ids=ids, attention_mask=mask, use_cache=False, logits_to_keep=1)
            except TypeError:
                result = model(input_ids=ids, attention_mask=mask, use_cache=False)
            logits = result.logits[:, -1, :]
            first = logits[:, first_token_id].detach().float().cpu().numpy()
            second = logits[:, second_token_id].detach().float().cpu().numpy()
    finally:
        for handle in handles:
            handle.remove()
    rows = []
    for index, ratio in enumerate(signed_ratios):
        rows.append({
            "first_label_logit": float(first[index]),
            "second_label_logit": float(second[index]),
            "raw_label_margin": float(first[index] - second[index]),
            "signed_ratio": float(ratio),
            "ratio": abs(float(ratio)),
            "total_delta_l2": float(math.sqrt(total_delta_sq[index])),
            "global_energy_ratio": float(math.sqrt(total_delta_sq[index] / max(total_base_sq[index], 1e-12))),
        })
    del ids, mask, result, logits
    cleanup_cuda()
    return rows


def run_final_state_intervention_batch(
    model: Any,
    baseline_last_hidden: torch.Tensor,
    directions: list[torch.Tensor],
    signed_ratios: list[float],
    first_token_id: int,
    second_token_id: int,
) -> list[dict[str, float]]:
    """Evaluate final-layer, final-token interventions without rerunning the decoder.

    This is exactly equivalent to a hook applied after the last decoder block at
    the assistant-prefill token, followed by the model's final normalization and
    output head. It makes the large matched-null and flip-search suites practical
    across several models.
    """
    if len(directions) != len(signed_ratios):
        raise ValueError("directions and ratios length mismatch")
    if not signed_ratios:
        return []
    norm = final_norm_module(model)
    head = model.get_output_embeddings()
    if head is None:
        raise AttributeError("The model does not expose an output embedding head.")
    device = head.weight.device
    dtype = head.weight.dtype
    base = baseline_last_hidden.detach().float().cpu()
    base_norm = float(base.norm())
    hidden_rows: list[torch.Tensor] = []
    delta_norms: list[float] = []
    for direction, ratio in zip(directions, signed_ratios):
        unit = F.normalize(direction.detach().float().cpu(), dim=0)
        delta = unit * (float(ratio) * base_norm)
        hidden_rows.append(base + delta)
        delta_norms.append(float(delta.norm()))
    hidden = torch.stack(hidden_rows, dim=0).to(device=device, dtype=dtype)
    with torch.inference_mode():
        transformed = norm(hidden) if norm is not None else hidden
        rows = head.weight[[first_token_id, second_token_id]]
        logits = transformed @ rows.T
        if getattr(head, "bias", None) is not None:
            logits = logits + head.bias[[first_token_id, second_token_id]]
        logits = logits.detach().float().cpu()
    output: list[dict[str, float]] = []
    for index, ratio in enumerate(signed_ratios):
        first = float(logits[index, 0])
        second = float(logits[index, 1])
        output.append({
            "first_label_logit": first,
            "second_label_logit": second,
            "raw_label_margin": first - second,
            "signed_ratio": float(ratio),
            "ratio": abs(float(ratio)),
            "total_delta_l2": delta_norms[index],
            "global_energy_ratio": abs(float(ratio)),
            "evaluation_backend": "exact_final_state",
        })
    del hidden, logits
    cleanup_cuda()
    return output


# =============================================================================
# STATISTICS
# =============================================================================

def bootstrap_mean_ci(values: Iterable[Any], repeats: int | None = None, seed: int = cfg.RANDOM_SEED) -> tuple[float, float, float]:
    arr = finite(values)
    if len(arr) == 0:
        return math.nan, math.nan, math.nan
    mean = float(arr.mean())
    if len(arr) == 1:
        return mean, mean, mean
    repeats = repeats or cfg.BOOTSTRAP_REPEATS
    rng = np.random.default_rng(seed)
    samples = arr[rng.integers(0, len(arr), size=(repeats, len(arr)))].mean(axis=1)
    low, high = np.quantile(samples, [0.025, 0.975])
    return mean, float(low), float(high)


def signflip_p(values: Iterable[Any], repeats: int | None = None, seed: int = cfg.RANDOM_SEED) -> float:
    arr = finite(values)
    if len(arr) == 0:
        return math.nan
    observed = abs(float(arr.mean()))
    if len(arr) <= 15:
        total = 1 << len(arr)
        extreme = 0
        for mask in range(total):
            signs = np.fromiter((1.0 if (mask >> i) & 1 else -1.0 for i in range(len(arr))), float)
            extreme += abs(float(np.mean(arr * signs))) >= observed - 1e-12
        return extreme / total
    repeats = repeats or cfg.PERMUTATION_REPEATS
    rng = np.random.default_rng(seed)
    extreme = 0
    for _ in range(repeats):
        signs = rng.choice([-1.0, 1.0], size=len(arr))
        extreme += abs(float(np.mean(arr * signs))) >= observed - 1e-12
    return (extreme + 1) / (repeats + 1)


def spearman_perm(x: Iterable[Any], y: Iterable[Any], repeats: int | None = None, seed: int = cfg.RANDOM_SEED) -> tuple[float, float, int]:
    frame = pd.DataFrame({"x": list(x), "y": list(y)}).dropna()
    if len(frame) < 4 or frame.x.nunique() < 2 or frame.y.nunique() < 2:
        return math.nan, math.nan, len(frame)
    if scipy_stats is not None:
        rho = float(scipy_stats.spearmanr(frame.x, frame.y).statistic)
    else:
        rho = float(frame.x.rank().corr(frame.y.rank()))
    repeats = repeats or cfg.PERMUTATION_REPEATS
    rng = np.random.default_rng(seed)
    extreme = 0
    y_arr = frame.y.to_numpy(float)
    for _ in range(repeats):
        perm = rng.permutation(y_arr)
        value = float(scipy_stats.spearmanr(frame.x, perm).statistic) if scipy_stats is not None else float(frame.x.rank().corr(pd.Series(perm).rank()))
        extreme += abs(value) >= abs(rho) - 1e-12
    return rho, (extreme + 1) / (repeats + 1), len(frame)


def benjamini_hochberg(values: Sequence[float]) -> list[float]:
    arr = np.asarray(values, dtype=float)
    result = np.full_like(arr, np.nan)
    valid = np.flatnonzero(np.isfinite(arr))
    if len(valid) == 0:
        return result.tolist()
    order = valid[np.argsort(arr[valid])]
    adjusted = arr[order] * len(order) / np.arange(1, len(order) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    result[order] = np.minimum(adjusted, 1.0)
    return result.tolist()
