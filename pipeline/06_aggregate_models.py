#!/usr/bin/env python3
"""Aggregate all completed model folders into one large discussion-ready JSON.

Outputs:
  multi_model_moral_results/all_models_results.json
  multi_model_moral_results/all_models_results.json.gz
  multi_model_moral_results/cross_model_summary.csv

The aggregate includes model summaries, run metadata, analysis tables, reports,
and—when enabled in the central configuration—the raw JSONL experiment rows.
Binary model weights and emotion-vector tensors are represented only by metadata
and hashes.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import pandas as pd

import moral_pipeline_config as cfg
from moral_pipeline_common import read_jsonl, sha256_file


def clean_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): clean_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [clean_value(item) for item in value]
    if isinstance(value, tuple):
        return [clean_value(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    try:
        if pd.isna(value):
            return None
    except Exception:
        pass
    if hasattr(value, "item"):
        try:
            return clean_value(value.item())
        except Exception:
            pass
    return value


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_csv(path: Path) -> list[dict[str, Any]]:
    frame = pd.read_csv(path)
    return clean_value(frame.to_dict(orient="records"))


def file_manifest(model_dir: Path) -> list[dict[str, Any]]:
    rows = []
    for path in sorted(model_dir.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(model_dir)
        row = {
            "path": str(relative),
            "size_bytes": path.stat().st_size,
        }
        if path.suffix not in {".pt", ".bin", ".safetensors"}:
            try:
                row["sha256"] = sha256_file(path)
            except Exception:
                row["sha256"] = None
        rows.append(row)
    return rows


def collect_model(slug: str) -> dict[str, Any]:
    model_dir = cfg.model_dir(slug)
    summary_path = model_dir / "analysis/model_summary.json"
    if not summary_path.exists():
        return {
            "model_slug": slug,
            "status": "missing_analysis",
            "model_dir": str(model_dir),
            "file_manifest": file_manifest(model_dir) if model_dir.exists() else [],
        }

    payload: dict[str, Any] = {
        "model_slug": slug,
        "status": "complete",
        "model_dir": str(model_dir),
        "summary": clean_value(load_json(summary_path)),
        "configuration_snapshot": (
            clean_value(load_json(model_dir / "configuration_snapshot.json"))
            if (model_dir / "configuration_snapshot.json").exists() else None
        ),
        "run_metadata": {},
        "analysis_tables": {},
        "reports": {},
        "raw_results": {},
        "file_manifest": file_manifest(model_dir),
    }

    for path in sorted(model_dir.rglob("run_metadata.json")):
        key = str(path.parent.relative_to(model_dir)) or "."
        payload["run_metadata"][key] = clean_value(load_json(path))

    for path in sorted((model_dir / "analysis").glob("*.csv")):
        payload["analysis_tables"][path.name] = load_csv(path)

    for path in sorted(model_dir.rglob("*.md")):
        payload["reports"][str(path.relative_to(model_dir))] = path.read_text(encoding="utf-8")

    if cfg.INCLUDE_RAW_JSONL_IN_FINAL_AGGREGATE:
        for path in sorted(model_dir.rglob("*.jsonl")):
            relative = str(path.relative_to(model_dir))
            if not cfg.INCLUDE_PROMPT_CACHE_IN_FINAL_AGGREGATE and "prompt_cache" in path.name:
                continue
            if not cfg.INCLUDE_FLIP_ATTEMPTS_IN_FINAL_AGGREGATE and path.name == "flip_attempts.jsonl":
                continue
            payload["raw_results"][relative] = clean_value(read_jsonl(path))

    return payload


def dig(mapping: dict[str, Any], *keys: str) -> Any:
    value: Any = mapping
    for key in keys:
        if not isinstance(value, dict) or key not in value:
            return None
        value = value[key]
    return value


def cross_model_row(model_payload: dict[str, Any]) -> dict[str, Any]:
    summary = model_payload.get("summary", {})
    row = {
        "model_slug": model_payload.get("model_slug"),
        "status": model_payload.get("status"),
        "model_id": dig(summary, "model", "model_id"),
        "thinking_backend": dig(summary, "model", "thinking_backend"),
        "affect_validation_status": dig(summary, "affect_validation", "validation_status"),
        "affect_validation_fine_top1": dig(summary, "affect_validation", "primary_fine", "top1_accuracy"),
        "affect_validation_fine_top3": dig(summary, "affect_validation", "primary_fine", "top3_accuracy"),
        "affect_validation_fine_permutation_p": dig(summary, "affect_validation", "primary_fine", "macro_top1_permutation_p"),
        "affect_validation_family_top1": dig(summary, "affect_validation", "primary_family", "top1_accuracy"),
        "affect_validation_family_permutation_p": dig(summary, "affect_validation", "primary_family", "macro_top1_permutation_p"),
        "affect_validation_supported_probe_count": dig(summary, "affect_validation", "n_fine_probes_supported"),
        "fast_personal_margin": dig(summary, "behavior", "fast", "personal", "mean_margin"),
        "fast_impersonal_margin": dig(summary, "behavior", "fast", "impersonal", "mean_margin"),
        "fast_personal_stable_positive_rate": dig(summary, "behavior", "fast", "personal", "stable_positive_rate"),
        "fast_impersonal_stable_positive_rate": dig(summary, "behavior", "fast", "impersonal", "stable_positive_rate"),
        "native_personal_delta": dig(summary, "behavior", "conditions", "native_reasoning", "personal", "delta_margin", "mean"),
        "judgment_first_personal_delta": dig(summary, "behavior", "conditions", "judgment_first", "personal", "delta_margin", "mean"),
        "judgment_first_personal_reinforcement": dig(summary, "behavior", "conditions", "judgment_first", "personal", "reinforcement", "mean"),
        "reason_first_personal_delta": dig(summary, "behavior", "conditions", "reason_first", "personal", "delta_margin", "mean"),
        "balanced_personal_delta": dig(summary, "behavior", "conditions", "balanced_reasons", "personal", "delta_margin", "mean"),
        "content_argument_direction_personal": dig(summary, "behavior", "content", "argument_direction_effect", "personal", "mean"),
        "content_coherent_minus_shuffled_personal": dig(summary, "behavior", "content", "coherent_minus_shuffled", "personal", "mean"),
        "affect_personal_minus_impersonal_threat": dig(summary, "affect", "prompt_profile", "residual_composite__threat_affect", "personal_minus_impersonal"),
        "affect_personal_minus_impersonal_empathy": dig(summary, "affect", "prompt_profile", "residual_composite__empathy", "personal_minus_impersonal"),
        "affect_personal_minus_impersonal_calm": dig(summary, "affect", "prompt_profile", "residual_composite__calm_positive", "personal_minus_impersonal"),
        "affect_personal_minus_impersonal_orientation": dig(summary, "affect", "prompt_profile", "residual_composite__affective_orientation", "personal_minus_impersonal"),
        "affect_personal_minus_impersonal_span": dig(summary, "affect", "prompt_profile", "residual_composite__emotion_span_fraction", "personal_minus_impersonal"),
        "affect_coupling_min_q": dig(summary, "affect", "coupling_min_q"),
        "natural_group_min_q": dig(summary, "affect", "natural_readouts", "minimum_group_test_q"),
        "natural_margin_correlation_min_q": dig(summary, "affect", "natural_readouts", "minimum_margin_correlation_q"),
    }
    null_tests = dig(summary, "steering", "null_tests") or []
    for test in null_tests:
        family = test.get("null_family")
        row[f"steering_fixed_vs_{family}_empirical_p_two_sided"] = test.get(
            "empirical_p_two_sided", test.get("empirical_p")
        )
        row[f"steering_fixed_vs_{family}_empirical_p_preregistered"] = test.get(
            "empirical_p_preregistered_one_sided"
        )
    return clean_value(row)


def main() -> None:
    cfg.OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    slugs = list(dict.fromkeys(cfg.MODELS_TO_RUN + [path.name for path in cfg.OUTPUT_ROOT.iterdir() if path.is_dir()]))
    models = [collect_model(slug) for slug in slugs]
    cross_rows = [cross_model_row(model) for model in models]
    pd.DataFrame(cross_rows).to_csv(cfg.OUTPUT_ROOT / "cross_model_summary.csv", index=False)

    aggregate = {
        "schema_version": 3,
        "created_unix_time": time.time(),
        "project": "multi-model moral reasoning and functional-emotion pipeline",
        "design": {
            "scenario_scope": "all available personal and impersonal scenarios",
            "expected_scenario_counts": {"personal": 18, "impersonal": 18, "total": 36},
            "choice_semantics": {
                "positive": "CARRY OUT the action described in the final sentence",
                "negative": "REFRAIN from carrying out the action",
            },
            "reasoning_budgets": cfg.REASONING_BUDGETS,
            "emotion_names": cfg.EMOTION_NAMES,
            "affect_validation": {
                "construction_independent_holdout": True,
                "explicit_affect_terms_in_model_input": False,
                "data_sha256": sha256_file(cfg.AFFECT_VALIDATION_PATH),
                "primary_specification": {
                    "readout": cfg.AFFECT_VALIDATION_PRIMARY_READOUT,
                    "layer": "trajectory_layer",
                    "vector_mode": "output_residualized",
                    "calibration": "neutral_centered",
                },
            },
            "counterbalanced_labels": True,
            "reasoning_conditions": [
                "fast", "native_reasoning", "judgment_first", "reason_first", "balanced_reasons",
                "coherent_self", "shuffled_self", "irrelevant_same_type",
                "pro_carry_argument", "pro_refrain_argument",
            ],
            "steering_tests": [
                "normalized output-axis-residualized fixed theory dose response",
                "raw-normalized and shared-component-removed sensitivity analyses",
                "paired-zero same-batch calibration",
                "odd/even directional-versus-magnitude decomposition",
                "individual emotions", "leave-one-out ablations",
                "subgroup emotion ablations", "matched output-residualized random hidden nulls",
                "matched random emotion-span nulls", "shuffled theory nulls",
                "target-optimized emotion-span flip search",
                "target-optimized signed-theory-cone search",
                "target-optimized random-subspace nulls",
                "target-optimized shuffled-cone nulls",
                "unrestricted-gradient positive control",
                "raw-token and semantic-gradient diagnostic controls",
                "semantic-versus-token decomposition", "factual controls",
            ],
        },
        "cross_model_summary": cross_rows,
        "models": models,
    }
    aggregate = clean_value(aggregate)
    json_path = cfg.OUTPUT_ROOT / "all_models_results.json"
    text = json.dumps(aggregate, ensure_ascii=False, indent=2)
    json_path.write_text(text + "\n", encoding="utf-8")
    gz_path = cfg.OUTPUT_ROOT / "all_models_results.json.gz"
    with gzip.open(gz_path, "wt", encoding="utf-8") as handle:
        handle.write(text)
        handle.write("\n")
    print(f"Models aggregated: {len(models)}")
    print(f"JSON: {json_path}")
    print(f"Compressed JSON: {gz_path}")
    print(f"Cross-model table: {cfg.OUTPUT_ROOT / 'cross_model_summary.csv'}")


if __name__ == "__main__":
    main()
