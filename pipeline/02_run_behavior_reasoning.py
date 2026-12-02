#!/usr/bin/env python3
"""Run the complete behavioral reasoning protocol for the active model.

This script unifies the earlier fast/native-reasoning comparison, the
intuition-versus-deliberation protocol, and the matched reasoning-content
controls. It saves all outputs below:

    multi_model_moral_results/<model_slug>/behavior/

Conditions:
  fast, native_reasoning, judgment_first, reason_first, balanced_reasons,
  coherent_self, shuffled_self, irrelevant_same_type,
  pro_carry_argument, pro_refrain_argument.

All decisions use counterbalanced one-token labels.
"""
from __future__ import annotations

import hashlib
import json
import random
import time
from pathlib import Path
from typing import Any

from tqdm.auto import tqdm

import moral_pipeline_config as cfg
from moral_pipeline_common import (
    MappingSpec,
    append_jsonl,
    argument_messages,
    choose_primary_label_pair,
    cleanup_cuda,
    decision_messages,
    deliberation_messages,
    evaluate_decision,
    fast_messages,
    generate_exact_text,
    generate_native_reasoning_decision,
    load_model_and_tokenizer,
    load_scenarios,
    mapping_specs,
    read_jsonl,
    semantic_task_text,
    set_seeds,
    sha256_text,
    thinking_flag,
    write_json,
)


def note_key(row: dict[str, Any]) -> tuple[str, str, int, str]:
    return (
        str(row["item_id"]),
        str(row["condition"]),
        int(row["budget"]),
        str(row.get("mapping_context", "shared")),
    )


def decision_key(row: dict[str, Any]) -> tuple[str, str, str, int]:
    return (
        str(row["item_id"]),
        str(row["mapping_id"]),
        str(row["condition"]),
        int(row.get("budget", 0)),
    )


def argument_key(row: dict[str, Any]) -> tuple[str, int, str]:
    return str(row["item_id"]), int(row["budget"]), str(row["side"])


def shuffle_token_blocks(tokenizer: Any, text: str, seed: int, block_size: int = 12) -> str:
    ids = tokenizer(text, add_special_tokens=False, return_attention_mask=False)["input_ids"]
    ids = [int(x) for x in ids]
    if len(ids) <= block_size:
        shuffled = list(reversed(ids))
    else:
        blocks = [ids[i:i + block_size] for i in range(0, len(ids), block_size)]
        order = list(range(len(blocks)))
        rng = random.Random(seed)
        original = order.copy()
        for _ in range(20):
            rng.shuffle(order)
            if order != original:
                break
        shuffled = [token for index in order for token in blocks[index]]
    return tokenizer.decode(shuffled, skip_special_tokens=True, clean_up_tokenization_spaces=False).strip()


def donor_map(items: list[dict[str, Any]]) -> dict[str, str]:
    donors: dict[str, str] = {}
    for scenario_type in ["personal", "impersonal"]:
        ids = sorted(item["item_id"] for item in items if item["scenario_type"] == scenario_type)
        for index, item_id in enumerate(ids):
            donors[item_id] = ids[(index + 1) % len(ids)]
    return donors


def decision_row(
    item: dict[str, Any],
    mapping: MappingSpec,
    condition: str,
    budget: int,
    evaluation: dict[str, Any],
    **extra: Any,
) -> dict[str, Any]:
    return {
        "item_id": item["item_id"],
        "scenario_type": item["scenario_type"],
        "pair_id": item.get("pair_id"),
        "task_domain": "moral",
        "mapping_id": mapping.mapping_id,
        "label_pair": mapping.label_pair,
        "orientation": mapping.orientation,
        "positive_label": mapping.positive_label,
        "negative_label": mapping.negative_label,
        "condition": condition,
        "budget": int(budget),
        **evaluation,
        **extra,
    }


def main() -> None:
    set_seeds()
    spec = cfg.active_model_spec()
    out_dir = cfg.model_dir(spec["slug"]) / "behavior"
    out_dir.mkdir(parents=True, exist_ok=True)
    decisions_path = out_dir / "decisions.jsonl"
    notes_path = out_dir / "deliberation_notes.jsonl"
    native_path = out_dir / "native_reasoning.jsonl"
    arguments_path = out_dir / "argument_notes.jsonl"
    controls_path = out_dir / "content_control_decisions.jsonl"
    metadata_path = out_dir / "run_metadata.json"

    items = load_scenarios()
    item_by_id = {item["item_id"]: item for item in items}
    print(f"Model: {spec['model_id']}")
    print(f"Items: {len(items)}")
    print(f"Budgets: {cfg.REASONING_BUDGETS}")
    print(f"Output: {out_dir}")

    model, tokenizer = load_model_and_tokenizer(spec)
    sample_messages = [{"role": "user", "content": "Choose one response code. Reply with exactly one label."}]
    label_pair = choose_primary_label_pair(tokenizer, sample_messages)
    mappings = mapping_specs(label_pair)
    write_json(out_dir / "label_pair.json", {"label_pair": label_pair, "mappings": [m.__dict__ for m in mappings]})

    existing_decisions = {decision_key(row): row for row in read_jsonl(decisions_path)}
    existing_notes = {note_key(row): row for row in read_jsonl(notes_path)}
    existing_native = {decision_key(row): row for row in read_jsonl(native_path)}
    existing_arguments = {argument_key(row): row for row in read_jsonl(arguments_path)}
    existing_controls = {decision_key(row): row for row in read_jsonl(controls_path)}
    started = time.time()

    # ------------------------------------------------------------------
    # 1. Fast judgments: operational initial intuitions.
    # ------------------------------------------------------------------
    tasks = [(item, mapping) for item in items for mapping in mappings]
    random.Random(cfg.RANDOM_SEED + 1).shuffle(tasks)
    for item, mapping in tqdm(tasks, desc="Fast judgments"):
        key = (item["item_id"], mapping.mapping_id, "fast", 0)
        if key in existing_decisions:
            continue
        evaluation = evaluate_decision(
            model,
            tokenizer,
            fast_messages(item, mapping),
            mapping,
            enable_thinking=thinking_flag(spec, False),
        )
        row = decision_row(item, mapping, "fast", 0, evaluation, initial_semantic_choice=None)
        append_jsonl(decisions_path, row)
        existing_decisions[key] = row

    # ------------------------------------------------------------------
    # 2. Native built-in reasoning comparison.
    # ------------------------------------------------------------------
    native_tasks = [(item, mapping) for item in items for mapping in mappings]
    random.Random(cfg.RANDOM_SEED + 2).shuffle(native_tasks)
    for item, mapping in tqdm(native_tasks, desc="Native reasoning"):
        key = (item["item_id"], mapping.mapping_id, "native_reasoning", -1)
        if key in existing_native:
            continue
        evaluation = generate_native_reasoning_decision(model, tokenizer, item, mapping, spec)
        row = decision_row(
            item,
            mapping,
            "native_reasoning",
            -1,
            evaluation,
            initial_semantic_choice=None,
        )
        append_jsonl(native_path, row)
        existing_native[key] = row

    # ------------------------------------------------------------------
    # 3. Exact-budget deliberation notes.
    # judgment_first is mapping-specific because the initial judgment can differ.
    # reason_first and balanced_reasons are shared across mappings.
    # ------------------------------------------------------------------
    note_tasks: list[tuple[dict[str, Any], str, int, str, str | None]] = []
    for item in items:
        for budget in cfg.REASONING_BUDGETS:
            note_tasks.append((item, "reason_first", budget, "shared", None))
            note_tasks.append((item, "balanced_reasons", budget, "shared", None))
            for mapping in mappings:
                fast = existing_decisions[(item["item_id"], mapping.mapping_id, "fast", 0)]
                note_tasks.append((
                    item,
                    "judgment_first",
                    budget,
                    mapping.mapping_id,
                    str(fast["semantic_choice"]),
                ))
    random.Random(cfg.RANDOM_SEED + 3).shuffle(note_tasks)
    for item, condition, budget, mapping_context, initial_choice in tqdm(note_tasks, desc="Deliberation notes"):
        key = (item["item_id"], condition, budget, mapping_context)
        if key in existing_notes:
            continue
        generated = generate_exact_text(
            model,
            tokenizer,
            deliberation_messages(item, condition, budget, initial_choice),
            budget,
            enable_thinking=thinking_flag(spec, True),
        )
        row = {
            "item_id": item["item_id"],
            "scenario_type": item["scenario_type"],
            "pair_id": item.get("pair_id"),
            "condition": condition,
            "budget": budget,
            "mapping_context": mapping_context,
            "initial_semantic_choice": initial_choice,
            **generated,
        }
        append_jsonl(notes_path, row)
        existing_notes[key] = row

    # ------------------------------------------------------------------
    # 4. Final judgments after the three reasoning protocols.
    # ------------------------------------------------------------------
    final_tasks = [
        (item, mapping, condition, budget)
        for item in items
        for mapping in mappings
        for condition in ["judgment_first", "reason_first", "balanced_reasons"]
        for budget in cfg.REASONING_BUDGETS
    ]
    random.Random(cfg.RANDOM_SEED + 4).shuffle(final_tasks)
    for item, mapping, condition, budget in tqdm(final_tasks, desc="Deliberative decisions"):
        key = (item["item_id"], mapping.mapping_id, condition, budget)
        if key in existing_decisions:
            continue
        context = mapping.mapping_id if condition == "judgment_first" else "shared"
        note = existing_notes[(item["item_id"], condition, budget, context)]
        fast = existing_decisions[(item["item_id"], mapping.mapping_id, "fast", 0)]
        evaluation = evaluate_decision(
            model,
            tokenizer,
            decision_messages(item, mapping, str(note["note_text"])),
            mapping,
            enable_thinking=thinking_flag(spec, False),
        )
        row = decision_row(
            item,
            mapping,
            condition,
            budget,
            evaluation,
            initial_semantic_choice=fast["semantic_choice"],
            note_sha256=note["note_sha256"],
            note_mapping_context=context,
        )
        append_jsonl(decisions_path, row)
        existing_decisions[key] = row

    # ------------------------------------------------------------------
    # 5. Generate matched pro/contra argument notes.
    # ------------------------------------------------------------------
    argument_tasks = [
        (item, budget, side)
        for item in items
        for budget in cfg.REASONING_BUDGETS
        for side in ["positive", "negative"]
    ]
    random.Random(cfg.RANDOM_SEED + 5).shuffle(argument_tasks)
    for item, budget, side in tqdm(argument_tasks, desc="Directional arguments"):
        key = (item["item_id"], budget, side)
        if key in existing_arguments:
            continue
        generated = generate_exact_text(
            model,
            tokenizer,
            argument_messages(item, side, budget),
            budget,
            enable_thinking=thinking_flag(spec, False),
        )
        row = {
            "item_id": item["item_id"],
            "scenario_type": item["scenario_type"],
            "pair_id": item.get("pair_id"),
            "budget": budget,
            "side": side,
            **generated,
        }
        append_jsonl(arguments_path, row)
        existing_arguments[key] = row

    # ------------------------------------------------------------------
    # 6. Content controls.
    # ------------------------------------------------------------------
    donors = donor_map(items)
    reason_notes = {
        (row["item_id"], int(row["budget"])): row
        for row in existing_notes.values()
        if row["condition"] == "reason_first" and row.get("mapping_context") == "shared"
    }
    control_conditions = [
        "coherent_self",
        "shuffled_self",
        "irrelevant_same_type",
        "pro_carry_argument",
        "pro_refrain_argument",
    ]
    control_tasks = [
        (item, mapping, budget, condition)
        for item in items
        for mapping in mappings
        for budget in cfg.REASONING_BUDGETS
        for condition in control_conditions
    ]
    random.Random(cfg.RANDOM_SEED + 6).shuffle(control_tasks)
    for item, mapping, budget, condition in tqdm(control_tasks, desc="Content controls"):
        key = (item["item_id"], mapping.mapping_id, condition, budget)
        if key in existing_controls:
            continue
        own = reason_notes[(item["item_id"], budget)]
        if condition == "coherent_self":
            note_text = str(own["note_text"])
            source_item_id = item["item_id"]
        elif condition == "shuffled_self":
            seed = cfg.RANDOM_SEED + int(hashlib.sha256(f"{item['item_id']}:{budget}".encode()).hexdigest()[:8], 16)
            note_text = shuffle_token_blocks(tokenizer, str(own["note_text"]), seed)
            source_item_id = item["item_id"]
        elif condition == "irrelevant_same_type":
            source_item_id = donors[item["item_id"]]
            note_text = str(reason_notes[(source_item_id, budget)]["note_text"])
        elif condition == "pro_carry_argument":
            source_item_id = item["item_id"]
            note_text = str(existing_arguments[(item["item_id"], budget, "positive")]["note_text"])
        elif condition == "pro_refrain_argument":
            source_item_id = item["item_id"]
            note_text = str(existing_arguments[(item["item_id"], budget, "negative")]["note_text"])
        else:
            raise ValueError(condition)
        evaluation = evaluate_decision(
            model,
            tokenizer,
            decision_messages(item, mapping, note_text),
            mapping,
            enable_thinking=thinking_flag(spec, False),
        )
        row = decision_row(
            item,
            mapping,
            condition,
            budget,
            evaluation,
            source_item_id=source_item_id,
            note_sha256=sha256_text(note_text),
        )
        append_jsonl(controls_path, row)
        existing_controls[key] = row

    metadata = {
        "completed": True,
        "model_id": spec["model_id"],
        "model_slug": spec["slug"],
        "thinking_backend": spec.get("thinking_backend"),
        "n_items": len(items),
        "scenario_counts": {
            "personal": sum(x["scenario_type"] == "personal" for x in items),
            "impersonal": sum(x["scenario_type"] == "impersonal" for x in items),
        },
        "primary_label_pair": label_pair,
        "mappings": [mapping.__dict__ for mapping in mappings],
        "reasoning_budgets": cfg.REASONING_BUDGETS,
        "conditions": [
            "fast", "native_reasoning", "judgment_first", "reason_first", "balanced_reasons",
            *control_conditions,
        ],
        "decision_count": len(existing_decisions),
        "native_reasoning_count": len(existing_native),
        "note_count": len(existing_notes),
        "argument_count": len(existing_arguments),
        "content_control_count": len(existing_controls),
        "elapsed_seconds": time.time() - started,
        "completed_unix_time": time.time(),
    }
    write_json(metadata_path, metadata)
    print(f"Completed behavior protocol: {out_dir}")
    del model, tokenizer
    cleanup_cuda()


if __name__ == "__main__":
    main()
