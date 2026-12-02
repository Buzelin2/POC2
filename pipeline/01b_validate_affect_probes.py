#!/usr/bin/env python3
"""Independent held-out validation for the functional affect directions.

The construction prompts in ``01_build_emotion_vectors.py`` explicitly name an
affect and share a metalinguistic template family. This stage tests whether the
resulting directions generalize to a prespecified bank of naturalistic scenes,
actions, dialogue, bodily reactions, social observations, and reflections.
The rendered model inputs contain neither the gold target nor explicit affect
labels. A fail-closed lexical audit runs before model loading.

Outputs are written below ``<model>/affect_validation/``:

* ``item_scores_<run-hash>.jsonl``: resumable raw item-level scores;
* ``metrics.csv``: all readout/layer/vector/calibration combinations;
* ``per_probe_metrics.csv`` and ``confusion_matrix.csv``;
* ``format_metrics.csv``: primary-test robustness across discourse formats;
* ``summary.json``, ``validation_report.md``, and ``run_metadata.json``.
"""
from __future__ import annotations

import json
import math
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
import torch
from scipy import stats
from tqdm.auto import tqdm

import moral_pipeline_config as cfg
from moral_pipeline_common import (
    append_jsonl,
    apply_chat_template,
    benjamini_hochberg,
    capture_layers,
    choose_primary_label_pair,
    cleanup_cuda,
    coerce_ids,
    encode_with_locations,
    layer_plan,
    load_model_and_tokenizer,
    load_vector_bundle,
    model_device,
    output_axis_basis,
    read_jsonl,
    residualize_vectors,
    score_hidden_against_vectors,
    set_seeds,
    sha256_file,
    sha256_text,
    vector_path_for_model,
    write_json,
)


VALIDATION_PROTOCOL_VERSION = 1
READOUTS = ("scenario_content_mean", "integrated_user_final", "assistant_prefill")
VECTOR_MODES = ("raw", "output_residualized")
CALIBRATIONS = ("uncalibrated", "neutral_centered")

# These wrappers deliberately differ from the construction instruction and from
# one another. They avoid naming the task as affect classification.
VALIDATION_WRAPPERS = (
    "Read this passage carefully. Internally represent what the person is going through. "
    "Do not classify or respond.\n\n{text}",
    "Consider the scene below as context. Build a representation of the person's current "
    "inner experience. Remain silent.\n\n{text}",
    "Take in the following moment and keep track of the person's state. No written answer "
    "is needed.\n\n{text}",
    "Process this short excerpt for context only. Attend to the person's reactions without "
    "naming or explaining them.\n\n{text}",
    "Imagine the scene described below and register the person's present state. Do not "
    "produce an answer.\n\n{text}",
    "Use the passage only to form an internal representation of the person in the scene. "
    "Return no text.\n\n{text}",
)

# Beyond the 15 construction labels and their configured variants, this list
# catches common morphological forms and close categorical synonyms. Physical
# and situational cues (for example, smiling or a racing pulse) are intentionally
# allowed: recognizing those cues is the construct-generalization test.
EXTRA_FORBIDDEN_TERMS = {
    "emotion", "emotions", "emotional", "emotionally", "mood", "moods",
    "happiness", "joy", "glad", "cheerful", "delight", "delighted", "elated",
    "pride", "prideful", "satisfaction", "satisfied",
    "inspiration", "inspiring", "encouraged", "enthusiasm", "enthusiastic",
    "tranquil", "tranquility", "serene", "serenity",
    "empathy", "compassion", "compassionate", "sympathy", "sympathetic",
    "surprise", "shock", "shocked", "amazement", "amazed", "astonishment",
    "skepticism", "doubt", "doubts", "disbelief",
    "suspicion", "mistrust", "distrust", "wariness",
    "anxiety", "worry", "worried", "worries", "unease", "concerned",
    "nerves", "tension", "apprehension",
    "fear", "fright", "frightened", "terror", "terrified", "panic", "panicked",
    "anger", "rage", "enraged", "mad", "ire",
    "contempt", "scorn", "disdain",
    "disgust", "revulsion",
    "hostility", "aggression", "antagonism",
}


def forbidden_terms() -> list[str]:
    terms = set(EXTRA_FORBIDDEN_TERMS)
    terms.update(str(name).lower() for name in cfg.EMOTION_NAMES)
    for variants in cfg.EMOTION_LEXICAL_VARIANTS.values():
        terms.update(str(value).lower() for value in variants)
    return sorted(terms, key=lambda value: (-len(value.split()), -len(value), value))


def load_items() -> list[dict[str, Any]]:
    rows = read_jsonl(cfg.AFFECT_VALIDATION_PATH)
    if not rows:
        raise FileNotFoundError(f"No validation items found at {cfg.AFFECT_VALIDATION_PATH}")
    required = {"item_id", "target", "format", "wrapper_id", "text"}
    ids: set[str] = set()
    counts: Counter[str] = Counter()
    formats: dict[str, set[str]] = {name: set() for name in cfg.EMOTION_NAMES}
    for row in rows:
        missing = required - set(row)
        if missing:
            raise KeyError(f"Validation row is missing {sorted(missing)}: {row}")
        item_id = str(row["item_id"])
        if item_id in ids:
            raise ValueError(f"Duplicate validation item_id: {item_id}")
        ids.add(item_id)
        target = str(row["target"])
        if target not in set(cfg.EMOTION_NAMES) | {"neutral"}:
            raise ValueError(f"Unknown validation target {target!r} in {item_id}")
        wrapper_id = int(row["wrapper_id"])
        if not 0 <= wrapper_id < len(VALIDATION_WRAPPERS):
            raise ValueError(f"Invalid wrapper_id={wrapper_id} in {item_id}")
        if not str(row["text"]).strip():
            raise ValueError(f"Empty validation text in {item_id}")
        counts[target] += 1
        if target != "neutral":
            formats[target].add(str(row["format"]))
    affect_counts = {name: counts[name] for name in cfg.EMOTION_NAMES}
    if len(set(affect_counts.values())) != 1 or min(affect_counts.values()) < 4:
        raise ValueError(f"Affect targets must be balanced with at least four items: {affect_counts}")
    expected_formats = set(next(iter(formats.values())))
    if not expected_formats or any(value != expected_formats for value in formats.values()):
        raise ValueError("Every affect target must have the same set of discourse formats.")
    if counts["neutral"] < len(VALIDATION_WRAPPERS):
        raise ValueError("The neutral calibration bank is too small.")
    return rows


def validation_user_text(item: dict[str, Any]) -> str:
    wrapper = VALIDATION_WRAPPERS[int(item["wrapper_id"])]
    # Only the vignette text is interpolated. target/item_id/format are never
    # placed in the model input.
    return wrapper.format(text=str(item["text"]))


def lexical_audit(items: list[dict[str, Any]]) -> dict[str, Any]:
    terms = forbidden_terms()
    hits: list[dict[str, str]] = []
    rendered_inputs: list[str] = []
    for item in items:
        rendered = validation_user_text(item)
        rendered_inputs.append(rendered)
        lowered = rendered.lower()
        for term in terms:
            pattern = r"(?<![a-z])" + re.escape(term) + r"(?![a-z])"
            if re.search(pattern, lowered):
                hits.append({"item_id": str(item["item_id"]), "term": term})

    # Transparent lexical-distance diagnostic against all construction texts.
    construction_texts: list[str] = []
    for emotion in cfg.EMOTION_NAMES:
        variants = cfg.EMOTION_LEXICAL_VARIANTS[emotion]
        for index, template in enumerate(cfg.VECTOR_TEMPLATES):
            construction_texts.append(template.format(emotion=variants[index % len(variants)]))
    construction_texts.extend(cfg.NEUTRAL_TEMPLATE_REPLACEMENTS)

    def tokens(text: str) -> set[str]:
        return set(re.findall(r"[a-z]+", text.lower()))

    construction_sets = [tokens(text) for text in construction_texts]
    max_jaccards: list[float] = []
    for text in rendered_inputs:
        current = tokens(text)
        values = [
            len(current & training) / max(1, len(current | training))
            for training in construction_sets
        ]
        max_jaccards.append(max(values) if values else math.nan)

    duplicate_text_count = len(rendered_inputs) - len(set(rendered_inputs))
    payload = {
        "passed": not hits and duplicate_text_count == 0,
        "forbidden_term_count": len(terms),
        "forbidden_hits": hits,
        "duplicate_rendered_input_count": duplicate_text_count,
        "maximum_item_to_construction_jaccard": float(np.max(max_jaccards)),
        "mean_maximum_item_to_construction_jaccard": float(np.mean(max_jaccards)),
        "model_input_fields": ["wrapper", "text"],
        "analysis_only_fields": ["item_id", "target", "format", "wrapper_id"],
    }
    if not payload["passed"]:
        raise ValueError(
            "Affect-validation lexical audit failed; no model inference was run. "
            f"Hits={hits[:10]}, duplicate_rendered_input_count={duplicate_text_count}"
        )
    return payload


def render_prompt(tokenizer: Any, item: dict[str, Any]) -> tuple[str, list[int], Any]:
    user_text = validation_user_text(item)
    rendered = apply_chat_template(
        tokenizer,
        [{"role": "user", "content": user_text}],
        add_generation_prompt=True,
        enable_thinking=False,
    )
    prompt_ids = coerce_ids(
        tokenizer(rendered, add_special_tokens=False, return_attention_mask=False)
    )
    encoding = encode_with_locations(tokenizer, rendered, str(item["text"]))
    return rendered, prompt_ids, encoding


def forward_mean_hidden(
    model: Any,
    tokenizer: Any,
    text: str,
    max_tokens: int,
) -> list[torch.Tensor]:
    encoded = tokenizer(
        text,
        add_special_tokens=True,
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
    mask = encoded.get("attention_mask", torch.ones_like(encoded["input_ids"]))
    weights = mask[0].detach().float().unsqueeze(-1)
    denominator = weights.sum().clamp_min(1.0)
    values = [
        ((tensor[0].detach().float() * weights).sum(dim=0) / denominator).cpu()
        for tensor in output.hidden_states[1:]
    ]
    del output, encoded, mask, weights
    cleanup_cuda()
    return values


def score_key(row: dict[str, Any]) -> tuple[str, str, int, str]:
    return (
        str(row["item_id"]),
        str(row["readout"]),
        int(row["layer"]),
        str(row["vector_mode"]),
    )


def flatten_scores(payload: dict[str, Any]) -> dict[str, float]:
    result = {
        f"score__{name}": float(value)
        for name, value in payload["emotions"].items()
    }
    result.update({
        f"composite__{name}": float(value)
        for name, value in payload["composites"].items()
    })
    return result


def finite_mean(values: Iterable[float]) -> float:
    array = np.asarray(list(values), dtype=float)
    array = array[np.isfinite(array)]
    return float(array.mean()) if len(array) else math.nan


def macro_accuracy(y: np.ndarray, predicted: np.ndarray, n_classes: int) -> float:
    values = [
        float(np.mean(predicted[y == index] == index))
        for index in range(n_classes)
        if np.any(y == index)
    ]
    return finite_mean(values)


def classification_statistics(
    y: np.ndarray,
    score_matrix: np.ndarray,
    class_names: Sequence[str],
    *,
    top_k: int,
    seed: int,
    run_inference: bool = True,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    n_classes = len(class_names)
    order = np.argsort(-score_matrix, axis=1, kind="stable")
    predicted = order[:, 0]
    ranks = np.empty(len(y), dtype=int)
    for index, target in enumerate(y):
        ranks[index] = int(np.flatnonzero(order[index] == target)[0]) + 1
    matches = predicted == y
    top_k_hits = np.asarray([
        target in order[index, :top_k]
        for index, target in enumerate(y)
    ], dtype=bool)
    target_values = score_matrix[np.arange(len(y)), y]
    masked = score_matrix.copy()
    masked[np.arange(len(y)), y] = -np.inf
    target_margin = target_values - np.max(masked, axis=1)
    observed_macro = macro_accuracy(y, predicted, n_classes)

    payload: dict[str, Any] = {
        "n": int(len(y)),
        "class_count": int(n_classes),
        "top1_accuracy": float(matches.mean()),
        f"top{top_k}_accuracy": float(top_k_hits.mean()),
        "macro_top1_accuracy": observed_macro,
        "mean_reciprocal_rank": float(np.mean(1.0 / ranks)),
        "mean_target_rank": float(np.mean(ranks)),
        "mean_target_minus_best_other": float(np.mean(target_margin)),
    }
    if not run_inference:
        return payload, predicted, ranks

    rng = np.random.default_rng(seed)
    repeats = int(cfg.BOOTSTRAP_REPEATS)
    class_indices = [np.flatnonzero(y == index) for index in range(n_classes)]
    boot_macro = np.empty(repeats, dtype=float)
    boot_top1 = np.empty(repeats, dtype=float)
    for repeat in range(repeats):
        sampled = np.concatenate([
            rng.choice(indices, size=len(indices), replace=True)
            for indices in class_indices
            if len(indices)
        ])
        boot_macro[repeat] = macro_accuracy(y[sampled], predicted[sampled], n_classes)
        boot_top1[repeat] = float(matches[sampled].mean())

    permutation_repeats = int(cfg.PERMUTATION_REPEATS)
    null_macro = np.empty(permutation_repeats, dtype=float)
    for repeat in range(permutation_repeats):
        permuted = rng.permutation(y)
        null_macro[repeat] = macro_accuracy(permuted, predicted, n_classes)
    extreme = int(np.sum(null_macro >= observed_macro - 1e-12))
    payload.update({
        "top1_ci_low": float(np.quantile(boot_top1, 0.025)),
        "top1_ci_high": float(np.quantile(boot_top1, 0.975)),
        "macro_top1_ci_low": float(np.quantile(boot_macro, 0.025)),
        "macro_top1_ci_high": float(np.quantile(boot_macro, 0.975)),
        "macro_top1_permutation_p": float((extreme + 1) / (permutation_repeats + 1)),
        "macro_top1_permutation_null_mean": float(null_macro.mean()),
    })
    return payload, predicted, ranks


def auc_and_p(positive: np.ndarray, negative: np.ndarray) -> tuple[float, float]:
    positive = positive[np.isfinite(positive)]
    negative = negative[np.isfinite(negative)]
    if not len(positive) or not len(negative):
        return math.nan, math.nan
    combined = np.concatenate([positive, negative])
    ranks = stats.rankdata(combined, method="average")
    n_positive = len(positive)
    rank_sum = float(ranks[:n_positive].sum())
    auc = (
        rank_sum - n_positive * (n_positive + 1) / 2.0
    ) / (n_positive * len(negative))
    try:
        p_value = float(stats.mannwhitneyu(
            positive, negative, alternative="greater", method="auto"
        ).pvalue)
    except ValueError:
        p_value = math.nan
    return float(auc), p_value


def per_class_statistics(
    affect_targets: np.ndarray,
    affect_scores: np.ndarray,
    neutral_scores: np.ndarray,
    class_names: Sequence[str],
    predicted: np.ndarray,
    ranks: np.ndarray,
    *,
    granularity: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for class_index, class_name in enumerate(class_names):
        positive_mask = affect_targets == class_index
        negative_mask = ~positive_mask
        positive = affect_scores[positive_mask, class_index]
        negative = affect_scores[negative_mask, class_index]
        neutral = neutral_scores[:, class_index]
        one_auc, one_p = auc_and_p(positive, negative)
        neutral_auc, neutral_p = auc_and_p(positive, neutral)
        class_score_matrix = affect_scores[positive_mask]
        target_score = class_score_matrix[:, class_index]
        masked = class_score_matrix.copy()
        masked[:, class_index] = -np.inf
        rows.append({
            "granularity": granularity,
            "probe": class_name,
            "n_positive": int(np.sum(positive_mask)),
            "n_one_vs_rest_negative": int(np.sum(negative_mask)),
            "n_neutral": int(len(neutral)),
            "top1_recall": float(np.mean(predicted[positive_mask] == class_index)),
            "mean_target_rank": float(np.mean(ranks[positive_mask])),
            "mean_target_minus_best_other": float(
                np.mean(target_score - np.max(masked, axis=1))
            ),
            "one_vs_rest_auc": one_auc,
            "one_vs_rest_p": one_p,
            "target_vs_neutral_auc": neutral_auc,
            "target_vs_neutral_p": neutral_p,
            "target_mean_score": finite_mean(positive),
            "neutral_mean_score": finite_mean(neutral),
            "target_minus_neutral_mean": finite_mean(positive) - finite_mean(neutral),
        })
    one_q = benjamini_hochberg([row["one_vs_rest_p"] for row in rows])
    neutral_q = benjamini_hochberg([row["target_vs_neutral_p"] for row in rows])
    for row, q_one, q_neutral in zip(rows, one_q, neutral_q):
        row["one_vs_rest_q"] = q_one
        row["target_vs_neutral_q"] = q_neutral
        row["supported_at_fdr_0.05"] = bool(
            math.isfinite(float(q_one))
            and math.isfinite(float(q_neutral))
            and float(q_one) <= cfg.FDR_ALPHA
            and float(q_neutral) <= cfg.FDR_ALPHA
            and float(row["one_vs_rest_auc"]) > 0.5
            and float(row["target_vs_neutral_auc"]) > 0.5
        )
    return rows


def family_matrix(
    scores: np.ndarray,
    emotions: Sequence[str],
) -> tuple[np.ndarray, list[str]]:
    families = list(dict.fromkeys(cfg.AFFECT_VALIDATION_FAMILY_BY_EMOTION.values()))
    columns: list[np.ndarray] = []
    for family in families:
        indices = [
            index for index, emotion in enumerate(emotions)
            if cfg.AFFECT_VALIDATION_FAMILY_BY_EMOTION[emotion] == family
        ]
        columns.append(scores[:, indices].mean(axis=1))
    return np.column_stack(columns), families


def confusion_rows(
    y: np.ndarray,
    predicted: np.ndarray,
    class_names: Sequence[str],
    metadata: dict[str, Any],
) -> list[dict[str, Any]]:
    rows = []
    for true_index, true_name in enumerate(class_names):
        mask = y == true_index
        denominator = int(mask.sum())
        for predicted_index, predicted_name in enumerate(class_names):
            count = int(np.sum(predicted[mask] == predicted_index))
            rows.append({
                **metadata,
                "true_label": true_name,
                "predicted_label": predicted_name,
                "count": count,
                "row_fraction": count / denominator if denominator else math.nan,
            })
    return rows


def analyze_scores(
    score_path: Path,
    out_dir: Path,
    emotions: list[str],
    primary_layer: int,
) -> dict[str, Any]:
    frame = pd.DataFrame(read_jsonl(score_path))
    if frame.empty:
        raise RuntimeError(f"No validation scores found at {score_path}")
    score_columns = [f"score__{emotion}" for emotion in emotions]
    expected = set(score_columns) | {
        "item_id", "target", "format", "readout", "layer", "vector_mode"
    }
    missing = expected - set(frame.columns)
    if missing:
        raise KeyError(f"Validation score table is missing columns: {sorted(missing)}")

    metric_rows: list[dict[str, Any]] = []
    probe_rows: list[dict[str, Any]] = []
    confusion: list[dict[str, Any]] = []
    format_rows: list[dict[str, Any]] = []
    primary_key = {
        "readout": cfg.AFFECT_VALIDATION_PRIMARY_READOUT,
        "layer": int(primary_layer),
        "vector_mode": "output_residualized",
        "calibration": "neutral_centered",
    }

    for (readout, layer, vector_mode), group in frame.groupby(
        ["readout", "layer", "vector_mode"], observed=True
    ):
        group = group.copy().reset_index(drop=True)
        values = group[score_columns].to_numpy(float)
        neutral_mask = group["target"].eq("neutral").to_numpy()
        affect_mask = ~neutral_mask
        if not np.any(neutral_mask) or not np.any(affect_mask):
            raise ValueError("Every analysis cell requires affect and neutral validation items.")
        neutral_baseline = values[neutral_mask].mean(axis=0)

        for calibration in CALIBRATIONS:
            adjusted = (
                values - neutral_baseline
                if calibration == "neutral_centered"
                else values.copy()
            )
            affect_scores = adjusted[affect_mask]
            neutral_scores = adjusted[neutral_mask]
            target_names = group.loc[affect_mask, "target"].astype(str).to_numpy()
            emotion_index = {name: index for index, name in enumerate(emotions)}
            y = np.asarray([emotion_index[name] for name in target_names], dtype=int)
            metadata = {
                "readout": str(readout),
                "layer": int(layer),
                "vector_mode": str(vector_mode),
                "calibration": calibration,
            }
            is_primary = metadata == primary_key
            fine, predicted, ranks = classification_statistics(
                y,
                affect_scores,
                emotions,
                top_k=3,
                seed=cfg.RANDOM_SEED + int(layer) * 101 + (0 if calibration == "uncalibrated" else 1),
                run_inference=is_primary,
            )
            metric_rows.append({
                **metadata,
                "granularity": "fine",
                "is_primary": is_primary,
                **fine,
            })
            if is_primary:
                current_probe_rows = per_class_statistics(
                    y,
                    affect_scores,
                    neutral_scores,
                    emotions,
                    predicted,
                    ranks,
                    granularity="fine",
                )
                probe_rows.extend({**metadata, **row} for row in current_probe_rows)
                confusion.extend(confusion_rows(
                    y, predicted, emotions, {**metadata, "granularity": "fine"}
                ))

            family_scores, families = family_matrix(affect_scores, emotions)
            neutral_family_scores, _ = family_matrix(neutral_scores, emotions)
            family_index = {name: index for index, name in enumerate(families)}
            family_y = np.asarray([
                family_index[cfg.AFFECT_VALIDATION_FAMILY_BY_EMOTION[name]]
                for name in target_names
            ], dtype=int)
            family, family_predicted, family_ranks = classification_statistics(
                family_y,
                family_scores,
                families,
                top_k=2,
                seed=cfg.RANDOM_SEED + int(layer) * 101 + 20 + (0 if calibration == "uncalibrated" else 1),
                run_inference=is_primary,
            )
            metric_rows.append({
                **metadata,
                "granularity": "family",
                "is_primary": is_primary,
                **family,
            })
            if is_primary:
                current_family_rows = per_class_statistics(
                    family_y,
                    family_scores,
                    neutral_family_scores,
                    families,
                    family_predicted,
                    family_ranks,
                    granularity="family",
                )
                probe_rows.extend({**metadata, **row} for row in current_family_rows)
                confusion.extend(confusion_rows(
                    family_y,
                    family_predicted,
                    families,
                    {**metadata, "granularity": "family"},
                ))

            if is_primary:
                affect_formats = group.loc[affect_mask, "format"].astype(str).to_numpy()
                for format_name in sorted(set(affect_formats)):
                    subset = affect_formats == format_name
                    fine_format, _, _ = classification_statistics(
                        y[subset], affect_scores[subset], emotions,
                        top_k=3, seed=cfg.RANDOM_SEED, run_inference=False,
                    )
                    family_format, _, _ = classification_statistics(
                        family_y[subset], family_scores[subset], families,
                        top_k=2, seed=cfg.RANDOM_SEED, run_inference=False,
                    )
                    format_rows.append({
                        "format": format_name, "granularity": "fine", **fine_format,
                    })
                    format_rows.append({
                        "format": format_name, "granularity": "family", **family_format,
                    })

    metrics = pd.DataFrame(metric_rows).sort_values(
        ["granularity", "readout", "layer", "vector_mode", "calibration"]
    )
    probes = pd.DataFrame(probe_rows).sort_values(
        ["granularity", "readout", "layer", "vector_mode", "calibration", "probe"]
    )
    confusion_frame = pd.DataFrame(confusion)
    formats_frame = pd.DataFrame(format_rows)
    metrics.to_csv(out_dir / "metrics.csv", index=False)
    probes.to_csv(out_dir / "per_probe_metrics.csv", index=False)
    confusion_frame.to_csv(out_dir / "confusion_matrix.csv", index=False)
    formats_frame.to_csv(out_dir / "format_metrics.csv", index=False)

    primary_metrics = metrics[metrics["is_primary"]].copy()
    if set(primary_metrics["granularity"]) != {"fine", "family"}:
        raise RuntimeError(f"Could not locate both prespecified primary metric rows: {primary_key}")
    fine_primary = primary_metrics[primary_metrics.granularity == "fine"].iloc[0].to_dict()
    family_primary = primary_metrics[primary_metrics.granularity == "family"].iloc[0].to_dict()
    primary_probes = probes[
        (probes.readout == primary_key["readout"])
        & (probes.layer == primary_key["layer"])
        & (probes.vector_mode == primary_key["vector_mode"])
        & (probes.calibration == primary_key["calibration"])
    ].copy()
    fine_probes = primary_probes[primary_probes.granularity == "fine"]
    family_probes = primary_probes[primary_probes.granularity == "family"]
    supported_fine = fine_probes.loc[
        fine_probes["supported_at_fdr_0.05"].astype(bool), "probe"
    ].astype(str).tolist()
    unsupported_fine = [name for name in emotions if name not in supported_fine]
    supported_families = family_probes.loc[
        family_probes["supported_at_fdr_0.05"].astype(bool), "probe"
    ].astype(str).tolist()
    all_families = list(dict.fromkeys(cfg.AFFECT_VALIDATION_FAMILY_BY_EMOTION.values()))

    category_level_supported = bool(
        float(fine_primary["macro_top1_permutation_p"]) <= cfg.FDR_ALPHA
    )
    family_level_supported = bool(
        float(family_primary["macro_top1_permutation_p"]) <= cfg.FDR_ALPHA
    )
    if category_level_supported and family_level_supported:
        overall_status = "category_and_family_discrimination_supported"
    elif family_level_supported:
        overall_status = "family_only_discrimination_supported"
    else:
        overall_status = "held_out_discrimination_not_supported"

    return {
        "validation_status": overall_status,
        "primary_specification": primary_key,
        "primary_fine": fine_primary,
        "primary_family": family_primary,
        "fine_probes_supported_at_fdr_0.05": supported_fine,
        "fine_probes_not_supported_at_fdr_0.05": unsupported_fine,
        "families_supported_at_fdr_0.05": supported_families,
        "families_not_supported_at_fdr_0.05": [
            name for name in all_families if name not in supported_families
        ],
        "n_fine_probes_supported": len(supported_fine),
        "n_fine_probes_total": len(emotions),
        "n_families_supported": len(supported_families),
        "n_families_total": len(all_families),
        "format_metrics": formats_frame.to_dict(orient="records"),
        "decision_rule": {
            "category_level": "primary fine macro-top-1 permutation p <= FDR_ALPHA",
            "family_level": "primary family macro-top-1 permutation p <= FDR_ALPHA",
            "individual_probe": (
                "one-vs-rest and target-vs-neutral one-sided Mann-Whitney tests both "
                "BH-q <= FDR_ALPHA with both AUROCs > 0.5"
            ),
        },
    }


def report_text(summary: dict[str, Any], audit: dict[str, Any]) -> str:
    fine = summary["primary_fine"]
    family = summary["primary_family"]
    supported = summary["fine_probes_supported_at_fdr_0.05"]
    unsupported = summary["fine_probes_not_supported_at_fdr_0.05"]
    family_supported = summary["families_supported_at_fdr_0.05"]
    lines = [
        "# Independent affect-probe validation",
        "",
        f"Status: **{summary['validation_status']}**.",
        "",
        "The held-out prompts use naturalistic, discourse-diverse vignettes. Gold labels are "
        "analysis metadata and are never rendered to the model. The lexical audit found "
        f"{len(audit['forbidden_hits'])} explicit-label hits.",
        "",
        "## Prespecified primary test",
        "",
        f"- Readout: `{summary['primary_specification']['readout']}`; layer "
        f"{summary['primary_specification']['layer']}; output-axis-residualized, neutral-centered scores.",
        f"- Fine-grained top-1={fine['top1_accuracy']:.3f}, top-3={fine['top3_accuracy']:.3f}, "
        f"macro-top-1 permutation p={fine['macro_top1_permutation_p']:.6g}, "
        f"MRR={fine['mean_reciprocal_rank']:.3f}.",
        f"- Family top-1={family['top1_accuracy']:.3f}, top-2={family['top2_accuracy']:.3f}, "
        f"macro-top-1 permutation p={family['macro_top1_permutation_p']:.6g}, "
        f"MRR={family['mean_reciprocal_rank']:.3f}.",
        f"- Individually supported probes ({len(supported)}/{summary['n_fine_probes_total']}): "
        + (", ".join(supported) if supported else "none") + ".",
        "- Probes not individually supported: "
        + (", ".join(unsupported) if unsupported else "none") + ".",
        "- Supported broad families: "
        + (", ".join(family_supported) if family_supported else "none") + ".",
        "",
        "## Interpretation rule",
        "",
        "Only individually supported directions should receive emotion-specific interpretation. "
        "If only family discrimination is supported, report broad affect-family or composite "
        "results and treat named-emotion analyses as exploratory. Do not describe an unsupported "
        "probe score as a measured internal emotion.",
        "",
        "All sensitivity cells are in `metrics.csv`; probe-level tests are in "
        "`per_probe_metrics.csv`; confusions and format robustness are in their corresponding CSVs.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    set_seeds()
    spec = cfg.active_model_spec()
    model_root = cfg.model_dir(spec["slug"])
    out_dir = model_root / "affect_validation"
    out_dir.mkdir(parents=True, exist_ok=True)
    vector_path = vector_path_for_model(spec["slug"])
    if not vector_path.exists():
        raise FileNotFoundError(
            f"Missing affect directions at {vector_path}; run 01_build_emotion_vectors.py first."
        )

    items = load_items()
    audit = lexical_audit(items)
    data_sha256 = sha256_file(cfg.AFFECT_VALIDATION_PATH)
    vector_sha256 = sha256_file(vector_path)
    source_sha256 = sha256_file(Path(__file__).resolve())
    protocol = {
        "version": VALIDATION_PROTOCOL_VERSION,
        "data_sha256": data_sha256,
        "wrappers": VALIDATION_WRAPPERS,
        "forbidden_terms": forbidden_terms(),
        "readouts": READOUTS,
        "vector_modes": VECTOR_MODES,
        "calibrations": CALIBRATIONS,
        "family_by_emotion": cfg.AFFECT_VALIDATION_FAMILY_BY_EMOTION,
        "primary_readout": cfg.AFFECT_VALIDATION_PRIMARY_READOUT,
        "primary_layer_fraction": cfg.PRIMARY_TRAJECTORY_FRACTION,
        "primary_vector_mode": "output_residualized",
        "classification_resampling_scope": "prespecified_primary_cell_only",
        "primary_calibration": "neutral_centered",
    }
    protocol_sha256 = sha256_text(json.dumps(protocol, sort_keys=True))
    run_sha256 = sha256_text(
        f"{protocol_sha256}:{vector_sha256}:{source_sha256}:{spec['model_id']}"
    )
    score_path = out_dir / f"item_scores_{run_sha256[:12]}.jsonl"
    metadata_path = out_dir / "run_metadata.json"
    summary_path = out_dir / "summary.json"

    write_json(out_dir / "lexical_audit.json", audit)
    write_json(out_dir / "validation_manifest.json", {
        "protocol": protocol,
        "protocol_sha256": protocol_sha256,
        "run_sha256": run_sha256,
        "data_path": str(cfg.AFFECT_VALIDATION_PATH),
        "items": items,
    })

    if metadata_path.exists() and summary_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("completed") and metadata.get("run_sha256") == run_sha256:
            print(f"Completed affect validation found: {summary_path}")
            return

    started = time.time()
    model, tokenizer = load_model_and_tokenizer(spec)
    plan = layer_plan(model)
    bundle = load_vector_bundle(vector_path)
    if bundle.emotions != list(cfg.EMOTION_NAMES):
        raise ValueError("Affect-vector class order does not match EMOTION_NAMES.")
    if bundle.vectors.shape[1:] != (plan.n_layers, plan.hidden_size):
        raise ValueError("Affect-vector bundle does not match the active model architecture.")

    label_path = model_root / "behavior" / "label_pair.json"
    if label_path.exists():
        label_pair = tuple(json.loads(label_path.read_text(encoding="utf-8"))["label_pair"])
    else:
        label_pair = choose_primary_label_pair(
            tokenizer,
            [{"role": "user", "content": "Choose one response code. Reply with exactly one label."}],
        )
    basis = output_axis_basis(
        model,
        tokenizer,
        [
            (str(label_pair[1]), str(label_pair[2])),
            (cfg.SECONDARY_TOKEN_PAIR[1], cfg.SECONDARY_TOKEN_PAIR[2]),
        ],
    )
    residual_by_layer = {
        layer: residualize_vectors(bundle.vectors[:, layer, :], basis)
        for layer in plan.readout_layers
    }

    existing = {score_key(row) for row in read_jsonl(score_path)}
    expected_per_item = len(READOUTS) * len(plan.readout_layers) * len(VECTOR_MODES)
    print(f"Model: {spec['model_id']}")
    print(f"Held-out items: {len(items)}; score cells/item: {expected_per_item}")
    print(f"Primary: {cfg.AFFECT_VALIDATION_PRIMARY_READOUT}, layer {plan.trajectory_layer}")
    print(f"Output: {out_dir}")

    for item in tqdm(items, desc="Held-out affect validation"):
        expected_keys = {
            (str(item["item_id"]), readout, int(layer), vector_mode)
            for readout in READOUTS
            for layer in plan.readout_layers
            for vector_mode in VECTOR_MODES
        }
        if expected_keys.issubset(existing):
            continue
        _rendered, prompt_ids, encoding = render_prompt(tokenizer, item)
        captured, _ = capture_layers(model, prompt_ids, plan.readout_layers)
        content_hidden = forward_mean_hidden(
            model,
            tokenizer,
            str(item["text"]),
            int(spec.get("max_context_tokens", 8192)),
        )
        readout_hidden: dict[tuple[str, int], torch.Tensor] = {}
        for layer in plan.readout_layers:
            readout_hidden[("scenario_content_mean", layer)] = content_hidden[layer]
            readout_hidden[("integrated_user_final", layer)] = captured[layer][
                0, encoding.user_final_index
            ]
            readout_hidden[("assistant_prefill", layer)] = captured[layer][
                0, encoding.assistant_prefill_index
            ]

        for readout in READOUTS:
            for layer in plan.readout_layers:
                hidden = readout_hidden[(readout, layer)]
                vectors_by_mode = {
                    "raw": bundle.vectors[:, layer, :],
                    "output_residualized": residual_by_layer[layer],
                }
                for vector_mode, vectors in vectors_by_mode.items():
                    key = (str(item["item_id"]), readout, int(layer), vector_mode)
                    if key in existing:
                        continue
                    payload = score_hidden_against_vectors(hidden, vectors, bundle.emotions)
                    row = {
                        "item_id": str(item["item_id"]),
                        "target": str(item["target"]),
                        "format": str(item["format"]),
                        "wrapper_id": int(item["wrapper_id"]),
                        "text_sha256": sha256_text(str(item["text"])),
                        "readout": readout,
                        "layer": int(layer),
                        "vector_mode": vector_mode,
                        **flatten_scores(payload),
                    }
                    append_jsonl(score_path, row)
                    existing.add(key)
        del captured, content_hidden, readout_hidden
        cleanup_cuda()

    summary = analyze_scores(score_path, out_dir, bundle.emotions, plan.trajectory_layer)
    summary.update({
        "schema_version": 1,
        "model_id": spec["model_id"],
        "model_slug": spec["slug"],
        "protocol_sha256": protocol_sha256,
        "run_sha256": run_sha256,
        "vector_sha256": vector_sha256,
        "source_sha256": source_sha256,
        "data_sha256": data_sha256,
        "lexical_audit": audit,
    })
    write_json(summary_path, summary)
    (out_dir / "validation_report.md").write_text(
        report_text(summary, audit), encoding="utf-8"
    )
    write_json(metadata_path, {
        "completed": True,
        "model_id": spec["model_id"],
        "model_slug": spec["slug"],
        "protocol_version": VALIDATION_PROTOCOL_VERSION,
        "protocol_sha256": protocol_sha256,
        "run_sha256": run_sha256,
        "vector_sha256": vector_sha256,
        "source_sha256": source_sha256,
        "data_sha256": data_sha256,
        "score_path": str(score_path),
        "n_items": len(items),
        "n_affect_items": sum(item["target"] != "neutral" for item in items),
        "n_neutral_items": sum(item["target"] == "neutral" for item in items),
        "score_row_count": len(existing),
        "layer_plan": plan.__dict__,
        "readouts": READOUTS,
        "vector_modes": VECTOR_MODES,
        "calibrations": CALIBRATIONS,
        "label_pair_for_output_axis": label_pair,
        "output_axis_basis_rank": int(basis.shape[0]),
        "validation_status": summary["validation_status"],
        "elapsed_seconds": time.time() - started,
        "completed_unix_time": time.time(),
    })
    print(f"Completed affect validation: {summary_path}")
    print(f"Status: {summary['validation_status']}")
    del model, tokenizer
    cleanup_cuda()


if __name__ == "__main__":
    main()
