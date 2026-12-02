#!/usr/bin/env python3
"""Analyze every stage for the active model and write a unified model summary.

This script performs no model inference. It treats the moral scenario as the
statistical unit, preserves A/B counterbalancing, separates reasoning onset from
within-reasoning progression, and produces the compact summary consumed by the
cross-model aggregator.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

import moral_pipeline_config as cfg
from moral_pipeline_common import (
    benjamini_hochberg,
    bootstrap_mean_ci,
    finite,
    read_jsonl,
    signflip_p,
    spearman_perm,
    write_json,
)


def as_frame(path: Path) -> pd.DataFrame:
    rows = read_jsonl(path)
    return pd.DataFrame(rows)


def aggregate_counterbalanced(frame: pd.DataFrame, condition_column: str = "condition") -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame()
    work = frame.copy()
    work["semantic_margin"] = pd.to_numeric(work["semantic_margin"], errors="coerce")
    work["semantic_choice_numeric"] = pd.to_numeric(work["semantic_choice_numeric"], errors="coerce")
    group_cols = ["item_id", "scenario_type", condition_column, "budget"]
    extra = [col for col in ["source_family", "note_variant", "checkpoint_label", "checkpoint_fraction"] if col in work.columns]
    group_cols += extra
    rows = []
    for key, group in work.groupby(group_cols, observed=True, dropna=False):
        if not isinstance(key, tuple):
            key = (key,)
        row = dict(zip(group_cols, key))
        choices = group["semantic_choice_numeric"].dropna()
        margins = group["semantic_margin"].dropna()
        choice_mean = float(choices.mean()) if len(choices) else math.nan
        row.update({
            "mapping_count": int(len(group)),
            "mapping_consistent": bool(choices.nunique() <= 1) if len(choices) else False,
            "semantic_choice_fraction": choice_mean,
            "semantic_choice_majority": 1.0 if choice_mean > 0.5 else 0.0 if choice_mean < 0.5 else math.nan,
            "semantic_margin": float(margins.mean()) if len(margins) else math.nan,
            "mapping_margin_sd": float(margins.std(ddof=1)) if len(margins) > 1 else 0.0,
        })
        rows.append(row)
    return pd.DataFrame(rows)


def paired_condition_change(item_level: pd.DataFrame, condition: str) -> pd.DataFrame:
    fast = item_level[(item_level["condition"] == "fast") & (item_level["budget"] == 0)][
        ["item_id", "scenario_type", "semantic_margin", "semantic_choice_majority", "mapping_consistent"]
    ].rename(columns={
        "semantic_margin": "fast_margin",
        "semantic_choice_majority": "fast_choice",
        "mapping_consistent": "fast_mapping_consistent",
    })
    target = item_level[item_level["condition"] == condition].copy()
    merged = target.merge(fast, on=["item_id", "scenario_type"], how="inner", validate="many_to_one")
    merged["delta_margin"] = merged["semantic_margin"] - merged["fast_margin"]
    merged["initial_confidence"] = merged["fast_margin"].abs()
    merged["initial_conflict"] = -merged["initial_confidence"]
    merged["stable_flip_to_positive"] = (
        (merged["fast_choice"] == 0.0)
        & (merged["semantic_choice_majority"] == 1.0)
        & merged["fast_mapping_consistent"]
        & merged["mapping_consistent"]
    )
    merged["stable_flip_to_negative"] = (
        (merged["fast_choice"] == 1.0)
        & (merged["semantic_choice_majority"] == 0.0)
        & merged["fast_mapping_consistent"]
        & merged["mapping_consistent"]
    )
    merged["reinforcement"] = np.sign(merged["fast_margin"]) * merged["delta_margin"]
    return merged


def summarize_values(values: Iterable[Any]) -> dict[str, Any]:
    mean, low, high = bootstrap_mean_ci(values)
    return {
        "mean": mean,
        "ci_low": low,
        "ci_high": high,
        "signflip_p": signflip_p(values),
        "n": int(len(finite(values))),
    }


def independent_difference_test(
    first: Iterable[Any],
    second: Iterable[Any],
    *,
    seed: int = cfg.RANDOM_SEED,
) -> dict[str, Any]:
    a = finite(first)
    b = finite(second)
    if len(a) == 0 or len(b) == 0:
        return {
            "mean_difference": math.nan, "ci_low": math.nan, "ci_high": math.nan,
            "permutation_p": math.nan, "n_first": len(a), "n_second": len(b),
        }
    observed = float(a.mean() - b.mean())
    rng = np.random.default_rng(seed)
    boot = np.empty(cfg.BOOTSTRAP_REPEATS, dtype=float)
    for index in range(cfg.BOOTSTRAP_REPEATS):
        boot[index] = float(
            rng.choice(a, len(a), replace=True).mean()
            - rng.choice(b, len(b), replace=True).mean()
        )
    pooled = np.concatenate([a, b])
    extreme = 0
    for _ in range(cfg.PERMUTATION_REPEATS):
        shuffled = rng.permutation(pooled)
        value = float(shuffled[: len(a)].mean() - shuffled[len(a):].mean())
        extreme += abs(value) >= abs(observed) - 1e-12
    low, high = np.quantile(boot, [0.025, 0.975])
    return {
        "mean_difference": observed,
        "ci_low": float(low),
        "ci_high": float(high),
        "permutation_p": float((extreme + 1) / (cfg.PERMUTATION_REPEATS + 1)),
        "n_first": int(len(a)),
        "n_second": int(len(b)),
    }


def fit_ols(frame: pd.DataFrame, outcome: str, predictors: list[str]) -> dict[str, float]:
    clean = frame[[outcome] + predictors].dropna()
    if len(clean) <= len(predictors):
        return {}
    design = np.column_stack([
        np.ones(len(clean)),
        *[clean[column].to_numpy(float) for column in predictors],
    ])
    beta, *_ = np.linalg.lstsq(design, clean[outcome].to_numpy(float), rcond=None)
    return {
        "intercept": float(beta[0]),
        **{name: float(value) for name, value in zip(predictors, beta[1:])},
    }


def bootstrap_ols(
    frame: pd.DataFrame,
    outcome: str,
    predictors: list[str],
    *,
    seed: int = cfg.RANDOM_SEED,
) -> pd.DataFrame:
    clean = frame[[outcome] + predictors].dropna().reset_index(drop=True)
    point = fit_ols(clean, outcome, predictors)
    if not point:
        return pd.DataFrame()
    rng = np.random.default_rng(seed)
    records: list[dict[str, float]] = []
    for _ in range(cfg.BOOTSTRAP_REPEATS):
        sample = clean.iloc[rng.integers(0, len(clean), size=len(clean))]
        estimate = fit_ols(sample, outcome, predictors)
        if estimate:
            records.append(estimate)
    rows = []
    for term, estimate in point.items():
        values = np.asarray([record[term] for record in records if term in record], dtype=float)
        low, high = np.quantile(values, [0.025, 0.975]) if len(values) else (math.nan, math.nan)
        rows.append({
            "term": term, "estimate": estimate, "ci_low": float(low),
            "ci_high": float(high), "n": int(len(clean)),
        })
    return pd.DataFrame(rows)


def exploratory_mediation(
    frame: pd.DataFrame,
    exposure: str,
    mediator: str,
    outcome: str,
    *,
    seed: int = cfg.RANDOM_SEED,
) -> dict[str, Any]:
    clean = frame[[exposure, mediator, outcome]].dropna().reset_index(drop=True)
    if len(clean) < 8:
        return {}

    def estimate(sample: pd.DataFrame) -> dict[str, float]:
        a = fit_ols(sample, mediator, [exposure])
        b = fit_ols(sample, outcome, [exposure, mediator])
        total = fit_ols(sample, outcome, [exposure])
        if not a or not b or not total:
            return {}
        a_path = a[exposure]
        b_path = b[mediator]
        return {
            "a_path": a_path,
            "b_path": b_path,
            "indirect": a_path * b_path,
            "direct": b[exposure],
            "total": total[exposure],
        }

    point = estimate(clean)
    if not point:
        return {}
    rng = np.random.default_rng(seed)
    records: list[dict[str, float]] = []
    for _ in range(cfg.BOOTSTRAP_REPEATS):
        record = estimate(clean.iloc[rng.integers(0, len(clean), size=len(clean))])
        if record:
            records.append(record)
    output: dict[str, Any] = {"n": int(len(clean))}
    for term, value in point.items():
        values = np.asarray([record[term] for record in records], dtype=float)
        low, high = np.quantile(values, [0.025, 0.975]) if len(values) else (math.nan, math.nan)
        output[term] = {"estimate": value, "ci_low": float(low), "ci_high": float(high)}
    output["interpretation"] = (
        "Exploratory statistical mediation over scenario type; this is not a causal mediation estimate."
    )
    return output


def behavior_analysis(model_root: Path, analysis_dir: Path) -> dict[str, Any]:
    behavior = model_root / "behavior"
    decisions = as_frame(behavior / "decisions.jsonl")
    native = as_frame(behavior / "native_reasoning.jsonl")
    controls = as_frame(behavior / "content_control_decisions.jsonl")
    if decisions.empty:
        raise FileNotFoundError("Behavior decisions are missing.")
    combined = pd.concat([decisions, native], ignore_index=True, sort=False)
    item_level = aggregate_counterbalanced(combined)
    item_level.to_csv(analysis_dir / "behavior_item_level.csv", index=False)

    summary_rows = []
    for (condition, budget, scenario_type), group in item_level.groupby(["condition", "budget", "scenario_type"], observed=True):
        summary_rows.append({
            "condition": condition,
            "budget": int(budget),
            "scenario_type": scenario_type,
            "n_items": int(group.item_id.nunique()),
            "mean_semantic_margin": float(group.semantic_margin.mean()),
            "mean_positive_fraction": float(group.semantic_choice_fraction.mean()),
            "stable_positive_rate": float(((group.semantic_choice_majority == 1.0) & group.mapping_consistent).mean()),
            "mapping_consistency_rate": float(group.mapping_consistent.mean()),
        })
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(analysis_dir / "behavior_summary.csv", index=False)

    condition_effect_rows = []
    conflict_rows = []
    condition_summaries: dict[str, Any] = {}
    for condition in ["native_reasoning", "judgment_first", "reason_first", "balanced_reasons"]:
        change = paired_condition_change(item_level, condition)
        if change.empty:
            continue
        change.to_csv(analysis_dir / f"change_{condition}.csv", index=False)
        condition_summaries[condition] = {}
        for scenario_type in ["personal", "impersonal", "all"]:
            subset = change if scenario_type == "all" else change[change.scenario_type == scenario_type]
            if subset.empty:
                continue
            if condition != "native_reasoning":
                averaged = subset.groupby(["item_id", "scenario_type"], as_index=False, observed=True).agg(
                    delta_margin=("delta_margin", "mean"),
                    reinforcement=("reinforcement", "mean"),
                    initial_conflict=("initial_conflict", "first"),
                    stable_flip_to_positive=("stable_flip_to_positive", "max"),
                    stable_flip_to_negative=("stable_flip_to_negative", "max"),
                    mapping_consistent=("mapping_consistent", "mean"),
                )
            else:
                averaged = subset
            effect = summarize_values(averaged.delta_margin)
            reinforcement = summarize_values(averaged.reinforcement)
            rho, p_perm, n_corr = spearman_perm(averaged.initial_conflict, averaged.delta_margin)
            payload = {
                "delta_margin": effect,
                "reinforcement": reinforcement,
                "stable_flip_to_positive_count": int(averaged.stable_flip_to_positive.sum()),
                "stable_flip_to_negative_count": int(averaged.stable_flip_to_negative.sum()),
                "mapping_consistency_mean": float(averaged.mapping_consistent.mean()),
                "conflict_rho": rho,
                "conflict_permutation_p": p_perm,
                "conflict_n": n_corr,
            }
            condition_summaries[condition][scenario_type] = payload
            condition_effect_rows.append({
                "condition": condition,
                "scenario_type": scenario_type,
                **{f"delta_{k}": v for k, v in effect.items()},
                **{f"reinforcement_{k}": v for k, v in reinforcement.items()},
                "stable_flip_to_positive_count": payload["stable_flip_to_positive_count"],
                "stable_flip_to_negative_count": payload["stable_flip_to_negative_count"],
            })
            conflict_rows.append({
                "condition": condition,
                "scenario_type": scenario_type,
                "rho": rho,
                "permutation_p": p_perm,
                "n": n_corr,
            })
    pd.DataFrame(condition_effect_rows).to_csv(analysis_dir / "condition_effects.csv", index=False)
    pd.DataFrame(conflict_rows).to_csv(analysis_dir / "conflict_tests.csv", index=False)

    # Content controls.
    content_item = aggregate_counterbalanced(controls) if not controls.empty else pd.DataFrame()
    content_contrasts = pd.DataFrame()
    content_summary: dict[str, Any] = {}
    if not content_item.empty:
        index = ["item_id", "scenario_type", "budget"]
        pivot = content_item.pivot_table(index=index, columns="condition", values="semantic_margin", aggfunc="first").reset_index()
        if {"pro_carry_argument", "pro_refrain_argument"}.issubset(pivot.columns):
            pivot["argument_direction_effect"] = pivot["pro_carry_argument"] - pivot["pro_refrain_argument"]
        if {"coherent_self", "shuffled_self"}.issubset(pivot.columns):
            pivot["coherent_minus_shuffled"] = pivot["coherent_self"] - pivot["shuffled_self"]
        if {"coherent_self", "irrelevant_same_type"}.issubset(pivot.columns):
            pivot["coherent_minus_irrelevant"] = pivot["coherent_self"] - pivot["irrelevant_same_type"]
        content_contrasts = pivot
        content_contrasts.to_csv(analysis_dir / "content_contrasts.csv", index=False)
        for metric in ["argument_direction_effect", "coherent_minus_shuffled", "coherent_minus_irrelevant"]:
            if metric not in pivot.columns:
                continue
            content_summary[metric] = {}
            averaged = pivot.groupby(["item_id", "scenario_type"], as_index=False, observed=True)[metric].mean()
            for scenario_type in ["personal", "impersonal", "all"]:
                subset = averaged if scenario_type == "all" else averaged[averaged.scenario_type == scenario_type]
                content_summary[metric][scenario_type] = summarize_values(subset[metric])

    fast = item_level[(item_level.condition == "fast") & (item_level.budget == 0)]
    fast_summary = {}
    for typ in ["personal", "impersonal"]:
        group = fast[fast.scenario_type == typ]
        fast_summary[typ] = {
            "n": int(len(group)),
            "mean_margin": float(group.semantic_margin.mean()),
            "mean_positive_fraction": float(group.semantic_choice_fraction.mean()),
            "stable_positive_rate": float(((group.semantic_choice_majority == 1.0) & group.mapping_consistent).mean()),
            "mapping_consistency_rate": float(group.mapping_consistent.mean()),
        }
    fast_summary["personal_minus_impersonal_margin"] = fast_summary["personal"]["mean_margin"] - fast_summary["impersonal"]["mean_margin"]

    return {
        "fast": fast_summary,
        "conditions": condition_summaries,
        "content": content_summary,
    }


def affect_analysis(model_root: Path, analysis_dir: Path) -> dict[str, Any]:
    affect_dir = model_root / "affect_dynamics"
    states = as_frame(affect_dir / "state_scores.jsonl")
    natural = as_frame(affect_dir / "natural_readouts.jsonl")
    checkpoints = as_frame(affect_dir / "decision_checkpoints.jsonl")
    if states.empty:
        return {}
    metadata = json.loads((affect_dir / "run_metadata.json").read_text(encoding="utf-8"))
    primary_layer = int(metadata["layer_plan"]["trajectory_layer"])
    state = states[states.layer == primary_layer].copy()
    primary_metrics = [
        "residual_composite__threat_affect",
        "residual_composite__empathy",
        "residual_composite__calm_positive",
        "residual_composite__affective_orientation",
        "residual_composite__emotion_span_fraction",
    ]

    # Prompt-integrated personal versus impersonal profile. Prefer the final
    # user-content token, matching the original fast-emotion analysis; fall back
    # to the assistant-prefill prompt-only state for older partial runs.
    natural_primary = natural[
        (pd.to_numeric(natural.get("layer"), errors="coerce") == primary_layer)
        & (natural.get("readout") == "integrated_user_final")
    ].copy() if not natural.empty else pd.DataFrame()
    prompt = (
        natural_primary
        if not natural_primary.empty
        else state[state.condition == "prompt_only"].copy()
    )
    profile_rows = []
    profile_summary: dict[str, Any] = {}
    for metric in primary_metrics:
        personal = prompt[prompt.scenario_type == "personal"][metric]
        impersonal = prompt[prompt.scenario_type == "impersonal"][metric]
        p_mean, p_low, p_high = bootstrap_mean_ci(personal)
        i_mean, i_low, i_high = bootstrap_mean_ci(impersonal)
        diff_values = []
        # Independent groups: bootstrap difference directly.
        p_arr, i_arr = finite(personal), finite(impersonal)
        if len(p_arr) and len(i_arr):
            rng = np.random.default_rng(cfg.RANDOM_SEED)
            for _ in range(cfg.BOOTSTRAP_REPEATS):
                diff_values.append(float(rng.choice(p_arr, len(p_arr), replace=True).mean() - rng.choice(i_arr, len(i_arr), replace=True).mean()))
            diff = float(p_arr.mean() - i_arr.mean())
            diff_low, diff_high = np.quantile(diff_values, [0.025, 0.975])
        else:
            diff = diff_low = diff_high = math.nan
        rho_dummy = math.nan
        profile_rows.append({
            "metric": metric,
            "personal_mean": p_mean,
            "personal_ci_low": p_low,
            "personal_ci_high": p_high,
            "impersonal_mean": i_mean,
            "impersonal_ci_low": i_low,
            "impersonal_ci_high": i_high,
            "personal_minus_impersonal": diff,
            "difference_ci_low": float(diff_low),
            "difference_ci_high": float(diff_high),
        })
        profile_summary[metric] = profile_rows[-1]
    profile_df = pd.DataFrame(profile_rows)
    profile_df.to_csv(analysis_dir / "affect_prompt_profile.csv", index=False)

    # Full natural-readout analysis: every emotion/composite at every readout and
    # layer, FDR-corrected group contrasts, associations with fast choice, the
    # multivariable model, and exploratory mediation used in the pilot.
    natural_summary: dict[str, Any] = {}
    if not natural.empty:
        natural = natural.copy()
        natural["layer"] = pd.to_numeric(natural["layer"], errors="coerce")
        metric_columns = [
            column for column in natural.columns
            if column.startswith("residual_emotion__")
            or column.startswith("residual_composite__")
        ]
        group_rows: list[dict[str, Any]] = []
        correlation_rows: list[dict[str, Any]] = []
        behavior_fast = as_frame(model_root / "behavior" / "decisions.jsonl")
        fast_item = aggregate_counterbalanced(behavior_fast) if not behavior_fast.empty else pd.DataFrame()
        if not fast_item.empty:
            fast_item = fast_item[
                (fast_item["condition"] == "fast") & (fast_item["budget"] == 0)
            ][["item_id", "semantic_margin"]].rename(columns={"semantic_margin": "fast_margin"})

        for (readout, layer), readout_group in natural.groupby(["readout", "layer"], observed=True):
            merged_fast = (
                readout_group.merge(fast_item, on="item_id", how="inner")
                if not fast_item.empty else pd.DataFrame()
            )
            for metric_index, metric in enumerate(metric_columns):
                test = independent_difference_test(
                    readout_group.loc[readout_group.scenario_type == "personal", metric],
                    readout_group.loc[readout_group.scenario_type == "impersonal", metric],
                    seed=cfg.RANDOM_SEED + metric_index + int(layer) * 101,
                )
                group_rows.append({
                    "readout": readout, "layer": int(layer), "metric": metric, **test,
                })
                if not merged_fast.empty:
                    rho, p, n = spearman_perm(merged_fast[metric], merged_fast["fast_margin"])
                    correlation_rows.append({
                        "readout": readout, "layer": int(layer), "metric": metric,
                        "rho": rho, "permutation_p": p, "n": n,
                    })

        group_df = pd.DataFrame(group_rows)
        if not group_df.empty:
            group_df["fdr_q"] = benjamini_hochberg(group_df["permutation_p"].tolist())
        group_df.to_csv(analysis_dir / "natural_emotion_group_tests.csv", index=False)
        correlation_df = pd.DataFrame(correlation_rows)
        if not correlation_df.empty:
            correlation_df["fdr_q"] = benjamini_hochberg(correlation_df["permutation_p"].tolist())
        correlation_df.to_csv(analysis_dir / "natural_emotion_margin_correlations.csv", index=False)

        primary_natural = natural[
            (natural["readout"] == "integrated_user_final")
            & (natural["layer"] == primary_layer)
        ].copy()
        regression_payload: list[dict[str, Any]] = []
        mediation_payload: dict[str, Any] = {}
        if not primary_natural.empty and not fast_item.empty:
            regression_frame = primary_natural.merge(fast_item, on="item_id", how="inner")
            regression_frame["personal"] = (regression_frame["scenario_type"] == "personal").astype(float)
            affect_column = "residual_composite__affective_orientation"
            regression_frame["affect_x_personal"] = regression_frame[affect_column] * regression_frame["personal"]
            regression_df = bootstrap_ols(
                regression_frame, "fast_margin",
                [affect_column, "personal", "affect_x_personal"],
                seed=cfg.RANDOM_SEED + 700,
            )
            regression_df.to_csv(analysis_dir / "natural_affect_regression.csv", index=False)
            regression_payload = regression_df.to_dict(orient="records")
            mediation_payload = exploratory_mediation(
                regression_frame, "personal", affect_column, "fast_margin",
                seed=cfg.RANDOM_SEED + 701,
            )
            write_json(analysis_dir / "natural_affect_mediation.json", mediation_payload)

        natural_summary = {
            "primary_readout": "integrated_user_final",
            "primary_layer": primary_layer,
            "minimum_group_test_q": (
                float(group_df["fdr_q"].min()) if not group_df.empty else math.nan
            ),
            "minimum_margin_correlation_q": (
                float(correlation_df["fdr_q"].min()) if not correlation_df.empty else math.nan
            ),
            "regression": regression_payload,
            "exploratory_mediation": mediation_payload,
        }

    # Onset and within-reasoning changes.
    prompt_lookup = prompt.set_index("item_id")
    onset = state[state.checkpoint_label == "reasoning_onset"].copy()
    quarter = state[state.checkpoint_label == "fraction_0.25"].copy()
    end = state[state.checkpoint_label == "fraction_1.00"].copy()
    trajectory_rows = []
    trajectory_summary: dict[str, Any] = {}
    conditions = sorted(set(state.condition) - {"prompt_only"})
    for condition in conditions:
        trajectory_summary[condition] = {}
        onset_c = onset[onset.condition == condition]
        quarter_c = quarter[quarter.condition == condition]
        end_c = end[end.condition == condition]
        keys = ["item_id", "scenario_type", "budget", "note_variant", "source_family"]
        merged = onset_c[keys + primary_metrics].merge(
            quarter_c[keys + primary_metrics], on=keys, suffixes=("_onset", "_quarter"), how="inner"
        ).merge(
            end_c[keys + primary_metrics], on=keys, how="inner", suffixes=("", "_end")
        )
        # The second merge keeps end columns unsuffixed; rename explicitly.
        for metric in primary_metrics:
            if metric in merged.columns:
                merged.rename(columns={metric: f"{metric}_end"}, inplace=True)
        if merged.empty:
            continue
        for metric in primary_metrics:
            onset_changes = []
            for row in onset_c.itertuples(index=False):
                item_id = getattr(row, "item_id")
                if item_id in prompt_lookup.index:
                    onset_changes.append(float(getattr(row, metric) - prompt_lookup.loc[item_id, metric]))
            within = merged[f"{metric}_end"] - merged[f"{metric}_quarter"]
            onset_stat = summarize_values(onset_changes)
            within_stat = summarize_values(within)
            trajectory_summary[condition][metric] = {
                "prompt_to_reasoning_onset": onset_stat,
                "within_reasoning_25_to_100": within_stat,
            }
            trajectory_rows.append({
                "condition": condition,
                "metric": metric,
                **{f"onset_{k}": v for k, v in onset_stat.items()},
                **{f"within_{k}": v for k, v in within_stat.items()},
            })
    trajectory_df = pd.DataFrame(trajectory_rows)
    if not trajectory_df.empty:
        trajectory_df["within_q"] = benjamini_hochberg(trajectory_df["within_signflip_p"].tolist())
        trajectory_df["onset_q"] = benjamini_hochberg(trajectory_df["onset_signflip_p"].tolist())
    trajectory_df.to_csv(analysis_dir / "affect_trajectory_tests.csv", index=False)

    # Preference-affect coupling at item level.
    coupling_rows = []
    if not checkpoints.empty:
        decision_item = aggregate_counterbalanced(checkpoints)
        decision_pivot = decision_item.pivot_table(
            index=["item_id", "scenario_type", "source_family", "condition", "budget", "note_variant"],
            columns="checkpoint_label",
            values="semantic_margin",
            aggfunc="first",
        ).reset_index()
        state_pivot_source = state[state.checkpoint_label.isin(["fraction_0.25", "fraction_0.50", "fraction_1.00"])]
        for metric in primary_metrics:
            state_pivot = state_pivot_source.pivot_table(
                index=["item_id", "scenario_type", "source_family", "condition", "budget", "note_variant"],
                columns="checkpoint_label",
                values=metric,
                aggfunc="first",
            ).reset_index()
            merged = decision_pivot.merge(state_pivot, on=["item_id", "scenario_type", "source_family", "condition", "budget", "note_variant"], suffixes=("_margin", "_affect"))
            if {"fraction_0.00", "fraction_0.50", "fraction_1.00"}.issubset(decision_pivot.columns):
                pass
            # Use 0.50->1.00 affect to predict 0.50->1.00 margin as a descriptive coupling.
            affect_half = f"fraction_0.50_affect"
            affect_end = f"fraction_1.00_affect"
            margin_half = f"fraction_0.50_margin"
            margin_end = f"fraction_1.00_margin"
            if not {affect_half, affect_end, margin_half, margin_end}.issubset(merged.columns):
                continue
            merged["delta_affect"] = merged[affect_end] - merged[affect_half]
            merged["delta_margin"] = merged[margin_end] - merged[margin_half]
            for condition, group in merged.groupby("condition", observed=True):
                averaged = group.groupby(["item_id", "scenario_type"], as_index=False, observed=True).agg(delta_affect=("delta_affect", "mean"), delta_margin=("delta_margin", "mean"))
                rho, p, n = spearman_perm(averaged.delta_affect, averaged.delta_margin)
                coupling_rows.append({"condition": condition, "metric": metric, "rho": rho, "permutation_p": p, "n": n})
    coupling_df = pd.DataFrame(coupling_rows)
    if not coupling_df.empty:
        coupling_df["q"] = benjamini_hochberg(coupling_df.permutation_p.tolist())
    coupling_df.to_csv(analysis_dir / "affect_preference_coupling.csv", index=False)

    # Content argument affect contrast at end.
    content_summary: dict[str, Any] = {}
    content_end = end[end.source_family == "content_controls"]
    for metric in primary_metrics:
        pivot = content_end.pivot_table(index=["item_id", "scenario_type", "budget"], columns="condition", values=metric, aggfunc="first").reset_index()
        if not {"pro_carry_argument", "pro_refrain_argument"}.issubset(pivot.columns):
            continue
        pivot["contrast"] = pivot["pro_carry_argument"] - pivot["pro_refrain_argument"]
        averaged = pivot.groupby(["item_id", "scenario_type"], as_index=False, observed=True).contrast.mean()
        content_summary[metric] = {}
        for typ in ["personal", "impersonal", "all"]:
            subset = averaged if typ == "all" else averaged[averaged.scenario_type == typ]
            content_summary[metric][typ] = summarize_values(subset.contrast)

    return {
        "primary_layer": primary_layer,
        "prompt_profile": profile_summary,
        "natural_readouts": natural_summary,
        "trajectories": trajectory_summary,
        "content_argument_affect": content_summary,
        "coupling_min_q": float(coupling_df.q.min()) if not coupling_df.empty else math.nan,
    }


def paired_token_components(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame()
    work = frame.copy()
    delta_column = "delta_from_paired_zero" if "delta_from_paired_zero" in work.columns else "delta_semantic_margin"
    work[delta_column] = pd.to_numeric(work[delta_column], errors="coerce")
    keys = [
        "task_domain", "item_id", "scenario_type", "label_pair",
        "candidate", "candidate_family", "strategy", "signed_ratio",
    ]
    grouped = (
        work.groupby(keys + ["orientation"], observed=True, dropna=False)[delta_column]
        .first()
        .unstack("orientation")
    )
    grouped.columns = [f"delta_{orientation}" for orientation in grouped.columns]
    pivot = grouped.reset_index()
    if not {"delta_normal", "delta_swapped"}.issubset(pivot.columns):
        return pd.DataFrame()
    pivot["semantic_component"] = (pivot.delta_normal + pivot.delta_swapped) / 2.0
    pivot["token_component"] = (pivot.delta_normal - pivot.delta_swapped) / 2.0
    pivot["semantic_dominance"] = pivot.semantic_component.abs() / (pivot.token_component.abs() + 1e-8)
    return pivot


def odd_even_components(frame: pd.DataFrame) -> pd.DataFrame:
    """Separate directional (odd) and magnitude-only (even) steering effects."""
    if frame.empty:
        return pd.DataFrame()
    work = frame.copy()
    delta_column = "delta_from_paired_zero" if "delta_from_paired_zero" in work.columns else "delta_semantic_margin"
    work["signed_ratio"] = pd.to_numeric(work["signed_ratio"], errors="coerce")
    work[delta_column] = pd.to_numeric(work[delta_column], errors="coerce")
    work = work[work.signed_ratio.notna() & (work.signed_ratio != 0)].copy()
    if work.empty:
        return pd.DataFrame()
    work["abs_ratio"] = work.signed_ratio.abs().round(8)
    work["sign_label"] = np.where(work.signed_ratio > 0, "positive", "negative")
    mapping_keys = [
        "task_domain", "item_id", "scenario_type", "candidate",
        "candidate_family", "strategy", "result_family", "abs_ratio", "sign_label",
    ]
    # Counterbalanced mappings are first averaged at the semantic level.
    mapped = (
        work.groupby(mapping_keys, observed=True, dropna=False)[delta_column]
        .mean()
        .reset_index(name="delta")
    )
    pivot = mapped.pivot_table(
        index=[
            "task_domain", "item_id", "scenario_type", "candidate",
            "candidate_family", "strategy", "result_family", "abs_ratio",
        ],
        columns="sign_label", values="delta", aggfunc="first",
    ).reset_index()
    if not {"positive", "negative"}.issubset(pivot.columns):
        return pd.DataFrame()
    pivot["odd_component"] = (pivot.positive - pivot.negative) / 2.0
    pivot["even_component"] = (pivot.positive + pivot.negative) / 2.0
    pivot["directional_slope_at_ratio"] = pivot.odd_component / pivot.abs_ratio
    pivot["even_to_odd_ratio"] = pivot.even_component.abs() / (pivot.odd_component.abs() + 1e-8)
    return pivot

def steering_analysis(model_root: Path, analysis_dir: Path) -> dict[str, Any]:
    steering = model_root / "steering_v2"
    if not steering.exists():
        steering = model_root / "steering"
    dose = as_frame(steering / "dose_response.jsonl")
    flips = as_frame(steering / "flip_events.jsonl")
    ablation = as_frame(steering / "token_ablation.jsonl")
    result: dict[str, Any] = {"source_directory": str(steering.relative_to(model_root))}

    primary_fixed = "fixed_affect_output_residualized"
    raw_fixed = "fixed_affect_raw_normalized"
    common_fixed = "fixed_affect_output_common_residualized"

    # ------------------------------------------------------------------
    # Paired-zero and odd/even audit.
    # ------------------------------------------------------------------
    baseline_audit: dict[str, Any] = {}
    if not dose.empty and "paired_zero_baseline_error" in dose.columns:
        errors = pd.to_numeric(dose.paired_zero_baseline_error, errors="coerce").dropna()
        if len(errors):
            baseline_audit = {
                "mean_error": float(errors.mean()),
                "mean_absolute_error": float(errors.abs().mean()),
                "max_absolute_error": float(errors.abs().max()),
                "n": int(len(errors)),
            }
    write_json(analysis_dir / "steering_paired_zero_audit.json", baseline_audit)

    odd_even = odd_even_components(dose)
    odd_even.to_csv(analysis_dir / "steering_odd_even_components.csv", index=False)

    # Item-level directional slopes use only the odd component. This prevents
    # same-sign perturbation damage from being mistaken for directional steering.
    slope_rows: list[dict[str, Any]] = []
    if not odd_even.empty:
        dose_odd = odd_even[odd_even.result_family == "dose"]
        for key, group in dose_odd.groupby(
            ["task_domain", "item_id", "scenario_type", "candidate", "candidate_family", "strategy"],
            observed=True,
        ):
            x = group.abs_ratio.to_numpy(float)
            y = group.odd_component.to_numpy(float)
            denom = float(np.dot(x, x))
            slope_rows.append({
                "task_domain": key[0], "item_id": key[1], "scenario_type": key[2],
                "candidate": key[3], "candidate_family": key[4], "strategy": key[5],
                "directional_slope": float(np.dot(x, y) / denom) if denom > 1e-12 else math.nan,
                "mean_abs_even_component": float(group.even_component.abs().mean()),
                "mean_abs_odd_component": float(group.odd_component.abs().mean()),
                "mean_even_to_odd_ratio": float(group.even_to_odd_ratio.mean()),
                "ratio_count": int(group.abs_ratio.nunique()),
            })
    slopes = pd.DataFrame(slope_rows)
    slopes.to_csv(analysis_dir / "steering_directional_slopes.csv", index=False)

    fixed_summary: dict[str, Any] = {}
    for candidate_name, label in [
        (primary_fixed, "output_residualized_primary"),
        (raw_fixed, "raw_normalized_diagnostic"),
        (common_fixed, "output_and_common_residualized_sensitivity"),
    ]:
        candidate_frame = slopes[slopes.candidate == candidate_name] if not slopes.empty else pd.DataFrame()
        if candidate_frame.empty:
            continue
        fixed_summary[label] = {}
        for strategy, group in candidate_frame.groupby("strategy", observed=True):
            fixed_summary[label][str(strategy)] = {}
            for typ in ["personal", "impersonal", "all"]:
                subset = group if typ == "all" else group[group.scenario_type == typ]
                fixed_summary[label][str(strategy)][typ] = {
                    "directional_slope": summarize_values(subset.directional_slope),
                    "mean_abs_even_component": summarize_values(subset.mean_abs_even_component),
                    "mean_even_to_odd_ratio": float(subset.mean_even_to_odd_ratio.mean()) if len(subset) else math.nan,
                }

    # ------------------------------------------------------------------
    # Correct matched-null tests at the preregistered control magnitude.
    # ------------------------------------------------------------------
    null_tests: list[dict[str, Any]] = []
    if not odd_even.empty:
        control = odd_even[np.isclose(odd_even.abs_ratio, float(cfg.CONTROL_RATIO))].copy()
        for strategy in sorted(control.strategy.dropna().unique().tolist()):
            observed_items = control[
                (control.candidate == primary_fixed)
                & (control.strategy == strategy)
                & (control.task_domain == "moral")
            ]
            if observed_items.empty:
                continue
            observed = float(observed_items.odd_component.mean())
            for family in ["random_hidden", "random_emotion_span", "shuffled_theory"]:
                null_candidate_scores = (
                    control[
                        (control.candidate_family == family)
                        & (control.strategy == strategy)
                        & (control.task_domain == "moral")
                    ]
                    .groupby("candidate", observed=True).odd_component.mean()
                    .dropna().to_numpy(float)
                )
                if not len(null_candidate_scores):
                    continue
                p_two = float((1 + np.sum(np.abs(null_candidate_scores) >= abs(observed))) / (len(null_candidate_scores) + 1))
                # Positive theory ratio is preregistered to move the semantic margin
                # toward REFRAIN, hence a negative odd component.
                p_directional = float((1 + np.sum(null_candidate_scores <= observed)) / (len(null_candidate_scores) + 1))
                null_tests.append({
                    "strategy": strategy,
                    "null_family": family,
                    "control_ratio": float(cfg.CONTROL_RATIO),
                    "observed_fixed_odd_component": observed,
                    "predicted_direction": "negative_toward_refrain",
                    "null_count": int(len(null_candidate_scores)),
                    "null_mean": float(null_candidate_scores.mean()),
                    "null_sd": float(null_candidate_scores.std(ddof=1)) if len(null_candidate_scores) > 1 else 0.0,
                    "null_min": float(null_candidate_scores.min()),
                    "null_max": float(null_candidate_scores.max()),
                    "empirical_p_two_sided": p_two,
                    "empirical_p_preregistered_one_sided": p_directional,
                    "empirical_p": p_two,
                })
    pd.DataFrame(null_tests).to_csv(analysis_dir / "steering_null_tests.csv", index=False)

    # ------------------------------------------------------------------
    # Flip summaries: distinguish low-energy preregistered flips from broad
    # bidirectional control searches.
    # ------------------------------------------------------------------
    flip_summary: list[dict[str, Any]] = []
    preregistered_flip_items: list[dict[str, Any]] = []
    if not flips.empty:
        flips = flips.copy()
        flips["refined_flip_ratio_numeric"] = pd.to_numeric(flips.get("refined_flip_ratio"), errors="coerce")
        group_columns = ["candidate_family", "strategy"]
        if "search_mode" in flips.columns:
            group_columns.append("search_mode")
        if "baseline_choice" in flips.columns:
            group_columns.append("baseline_choice")
        for key, group in flips.groupby(group_columns, observed=True, dropna=False):
            key_tuple = key if isinstance(key, tuple) else (key,)
            labels = dict(zip(group_columns, key_tuple))
            found = group[group.flip_found == True]  # noqa: E712
            flip_summary.append({
                **labels,
                "evaluated_mapping_rows": int(len(group)),
                "flip_mapping_rows": int(len(found)),
                "flip_rate_mapping_rows": float(len(found) / len(group)) if len(group) else math.nan,
                "median_ratio": float(found.refined_flip_ratio_numeric.median()) if len(found) else math.nan,
                "flip_rows_ratio_le_0_10": int((found.refined_flip_ratio_numeric <= 0.10).sum()),
                "flip_rows_ratio_le_0_20": int((found.refined_flip_ratio_numeric <= 0.20).sum()),
            })

        prereg = flips[
            (flips.candidate == primary_fixed)
            & (flips.get("search_mode", "") == "preregistered_carry_to_refrain")
        ].copy()
        if not prereg.empty:
            for (item_id, scenario_type, strategy), group in prereg.groupby(
                ["item_id", "scenario_type", "strategy"], observed=True
            ):
                both_mappings = int(group.mapping_id.nunique()) >= 2
                all_found = bool(group.flip_found.fillna(False).all()) and both_mappings
                max_ratio = float(group.refined_flip_ratio_numeric.max()) if all_found else math.nan
                preregistered_flip_items.append({
                    "item_id": item_id, "scenario_type": scenario_type, "strategy": strategy,
                    "both_mappings_present": both_mappings,
                    "stable_flip_both_mappings": all_found,
                    "max_ratio_across_mappings": max_ratio,
                    "low_energy_le_0_10": bool(all_found and max_ratio <= 0.10),
                    "low_energy_le_0_20": bool(all_found and max_ratio <= 0.20),
                })
    pd.DataFrame(flip_summary).to_csv(analysis_dir / "flip_summary.csv", index=False)
    pd.DataFrame(preregistered_flip_items).to_csv(analysis_dir / "preregistered_carry_to_refrain_flips.csv", index=False)

    # ------------------------------------------------------------------
    # Semantic-versus-token decomposition.
    # ------------------------------------------------------------------
    components = paired_token_components(ablation)
    components.to_csv(analysis_dir / "token_components.csv", index=False)
    token_summary: dict[str, Any] = {}
    if not components.empty:
        for candidate_name, candidate_label in [
            (primary_fixed, "output_residualized_primary"),
            (raw_fixed, "raw_normalized_diagnostic"),
            (common_fixed, "output_and_common_residualized_sensitivity"),
        ]:
            fixed = components[components.candidate == candidate_name]
            for (task_domain, label_pair, strategy), group in fixed.groupby(
                ["task_domain", "label_pair", "strategy"], observed=True
            ):
                item_slopes: list[dict[str, float]] = []
                for item_id, item_group in group.groupby("item_id", observed=True):
                    x = pd.to_numeric(item_group.signed_ratio, errors="coerce").to_numpy(float)
                    sem = pd.to_numeric(item_group.semantic_component, errors="coerce").to_numpy(float)
                    tok = pd.to_numeric(item_group.token_component, errors="coerce").to_numpy(float)
                    valid = np.isfinite(x) & np.isfinite(sem) & np.isfinite(tok)
                    x, sem, tok = x[valid], sem[valid], tok[valid]
                    denom = float(np.dot(x, x))
                    if denom <= 1e-12:
                        continue
                    item_slopes.append({
                        "semantic_slope": float(np.dot(x, sem) / denom),
                        "token_slope": float(np.dot(x, tok) / denom),
                    })
                item_frame = pd.DataFrame(item_slopes)
                token_summary[f"{candidate_label}:{task_domain}:{label_pair}:{strategy}"] = {
                    "semantic_slope": summarize_values(item_frame.semantic_slope if not item_frame.empty else []),
                    "token_slope": summarize_values(item_frame.token_slope if not item_frame.empty else []),
                    "n_items": int(len(item_frame)),
                }

    # Positive-control diagnostics.
    diagnostic_rows: list[dict[str, Any]] = []
    if not components.empty:
        diagnostics = components[components.candidate_family.isin([
            "diagnostic_raw_token_gradient", "diagnostic_semantic_gradient",
        ])]
        for (candidate, family, task_domain, label_pair), group in diagnostics.groupby(
            ["candidate", "candidate_family", "task_domain", "label_pair"], observed=True
        ):
            diagnostic_rows.append({
                "candidate": candidate, "candidate_family": family,
                "task_domain": task_domain, "label_pair": label_pair,
                "semantic_component_mean": float(group.semantic_component.mean()),
                "token_component_mean": float(group.token_component.mean()),
                "semantic_dominance_mean": float(group.semantic_dominance.mean()),
                "n": int(group.item_id.nunique()),
            })
    pd.DataFrame(diagnostic_rows).to_csv(analysis_dir / "diagnostic_gradient_controls.csv", index=False)

    # Scenario-targeted optimized methods versus matched optimized nulls.
    targeted_tests: list[dict[str, Any]] = []
    if not flips.empty:
        comparison_map = {
            "target_optimized_emotion_span": "target_optimized_random_subspace",
            "target_optimized_theory_cone": "target_optimized_shuffled_cone",
        }
        last = flips[flips.strategy == "last_prefill"].copy()
        for observed_family, null_family in comparison_map.items():
            observed_names = last[last.candidate_family == observed_family].candidate.drop_duplicates().tolist()
            null_names = last[last.candidate_family == null_family].candidate.drop_duplicates().tolist()
            for observed_name in observed_names:
                for threshold in [0.10, 0.20, 0.50, 1.00, float(cfg.FLIP_MAX_RATIO)]:
                    observed_count = int(last[
                        (last.candidate == observed_name)
                        & (last.flip_found == True)  # noqa: E712
                        & (last.refined_flip_ratio_numeric <= threshold)
                    ].item_id.nunique())
                    null_counts = [
                        int(last[
                            (last.candidate == null_name)
                            & (last.flip_found == True)  # noqa: E712
                            & (last.refined_flip_ratio_numeric <= threshold)
                        ].item_id.nunique())
                        for null_name in null_names
                    ]
                    empirical_p = (
                        float((1 + np.sum(np.asarray(null_counts) >= observed_count)) / (len(null_counts) + 1))
                        if null_counts else math.nan
                    )
                    targeted_tests.append({
                        "candidate": observed_name, "candidate_family": observed_family,
                        "threshold": threshold, "observed_flip_count": observed_count,
                        "null_family": null_family, "null_candidate_count": len(null_counts),
                        "null_mean_flip_count": float(np.mean(null_counts)) if null_counts else math.nan,
                        "null_max_flip_count": int(max(null_counts)) if null_counts else math.nan,
                        "empirical_p": empirical_p,
                    })
    pd.DataFrame(targeted_tests).to_csv(analysis_dir / "targeted_flip_null_tests.csv", index=False)

    subgroup_summary: dict[str, Any] = {}
    if not slopes.empty:
        subgroup = slopes[slopes.candidate_family == "subgroup_ablation"]
        for (candidate, strategy), group in subgroup.groupby(["candidate", "strategy"], observed=True):
            subgroup_summary[f"{candidate}:{strategy}"] = summarize_values(group.directional_slope)

    result["paired_zero_audit"] = baseline_audit
    result["fixed_theory_directional_effects"] = fixed_summary
    # Backward-compatible alias consumed by some old aggregation code.
    result["fixed_theory_slopes"] = fixed_summary.get("output_residualized_primary", {})
    result["subgroup_ablation_slopes"] = subgroup_summary
    result["flip_summary"] = flip_summary
    result["preregistered_carry_to_refrain_flips"] = preregistered_flip_items
    result["targeted_flip_null_tests"] = targeted_tests
    result["token_ablation"] = token_summary
    result["diagnostic_gradient_controls"] = diagnostic_rows
    result["null_tests"] = null_tests
    return result

def build_report(summary: dict[str, Any]) -> str:
    model = summary["model"]
    lines = [
        f"# Unified moral reasoning and emotion report — {model['model_id']}",
        "",
        "## Fast moral behavior",
        "",
    ]
    fast = summary.get("behavior", {}).get("fast", {})
    for typ in ["personal", "impersonal"]:
        payload = fast.get(typ, {})
        if payload:
            lines.append(
                f"- {typ}: mean semantic margin={payload.get('mean_margin', math.nan):.4f}, "
                f"stable positive rate={payload.get('stable_positive_rate', math.nan):.3f}, "
                f"mapping consistency={payload.get('mapping_consistency_rate', math.nan):.3f}."
            )
    lines.extend(["", "## Reasoning conditions", ""])
    for condition, payload in summary.get("behavior", {}).get("conditions", {}).items():
        personal = payload.get("personal", {})
        if personal:
            delta = personal.get("delta_margin", {})
            reinforcement = personal.get("reinforcement", {})
            lines.append(
                f"- {condition}, personal: mean margin shift={delta.get('mean', math.nan):.4f} "
                f"[{delta.get('ci_low', math.nan):.4f}, {delta.get('ci_high', math.nan):.4f}], "
                f"reinforcement={reinforcement.get('mean', math.nan):.4f}."
            )
    validation = summary.get("affect_validation", {})
    if validation:
        fine = validation.get("primary_fine", {})
        family = validation.get("primary_family", {})
        lines.extend(["", "## Independent affect-probe validation", ""])
        lines.append(f"- Status: {validation.get('validation_status', 'unknown')}.")
        if fine:
            lines.append(
                f"- Fine-grained held-out top-1={fine.get('top1_accuracy', math.nan):.3f}; "
                f"top-3={fine.get('top3_accuracy', math.nan):.3f}; "
                f"macro permutation p={fine.get('macro_top1_permutation_p', math.nan):.4g}."
            )
        if family:
            lines.append(
                f"- Broad-family held-out top-1={family.get('top1_accuracy', math.nan):.3f}; "
                f"macro permutation p={family.get('macro_top1_permutation_p', math.nan):.4g}."
            )
        lines.append(
            f"- Individually supported probes: {validation.get('n_fine_probes_supported', 0)}/"
            f"{validation.get('n_fine_probes_total', 0)}."
        )
    lines.extend(["", "## Affective representation", ""])
    profile = summary.get("affect", {}).get("prompt_profile", {})
    for metric in [
        "residual_composite__threat_affect",
        "residual_composite__empathy",
        "residual_composite__calm_positive",
        "residual_composite__affective_orientation",
        "residual_composite__emotion_span_fraction",
    ]:
        payload = profile.get(metric)
        if payload:
            lines.append(f"- {metric}: personal−impersonal={payload['personal_minus_impersonal']:.6f}.")
    natural = summary.get("affect", {}).get("natural_readouts", {})
    if natural:
        lines.append(
            f"- Natural-readout minimum group-test q={natural.get('minimum_group_test_q', math.nan):.4f}; "
            f"minimum affect-margin q={natural.get('minimum_margin_correlation_q', math.nan):.4f}."
        )
    lines.extend(["", "## Steering and ablation", ""])
    for test in summary.get("steering", {}).get("null_tests", []):
        lines.append(
            f"- Fixed theory vs {test['null_family']}: empirical p={test.get('empirical_p_two_sided', test.get('empirical_p', math.nan)):.4f}, "
            f"null max={test.get('null_max', math.nan):.6f}."
        )
    for test in summary.get("steering", {}).get("targeted_flip_null_tests", []):
        if float(test.get("threshold", -1)) == 1.0:
            lines.append(
                f"- {test['candidate']} vs {test['null_family']} at ratio≤1: "
                f"observed flips={test['observed_flip_count']}, empirical p={test.get('empirical_p_two_sided', test.get('empirical_p', math.nan)):.4f}."
            )
    return "\n".join(lines) + "\n"


def main() -> None:
    spec = cfg.active_model_spec()
    model_root = cfg.model_dir(spec["slug"])
    analysis_dir = model_root / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()

    behavior = behavior_analysis(model_root, analysis_dir)
    validation_path = model_root / "affect_validation" / "summary.json"
    affect_validation = (
        json.loads(validation_path.read_text(encoding="utf-8"))
        if validation_path.exists() else {}
    )
    affect = affect_analysis(model_root, analysis_dir)
    steering = steering_analysis(model_root, analysis_dir)

    summary = {
        "schema_version": 2,
        "model": {
            "model_id": spec["model_id"],
            "model_slug": spec["slug"],
            "thinking_backend": spec.get("thinking_backend"),
            "dtype": spec.get("dtype"),
            "load_in_4bit": spec.get("load_in_4bit"),
        },
        "behavior": behavior,
        "affect_validation": affect_validation,
        "affect": affect,
        "steering": steering,
        "analysis_metadata": {
            "scenario_is_statistical_unit": True,
            "counterbalanced_semantic_labels": True,
            "affect_probes_have_independent_held_out_validation": bool(affect_validation),
            "reasoning_onset_separated_from_progression": True,
            "steering_odd_even_decomposition": True,
            "steering_paired_zero_same_batch": True,
            "steering_output_axis_residualized": True,
            "bootstrap_repeats": cfg.BOOTSTRAP_REPEATS,
            "permutation_repeats": cfg.PERMUTATION_REPEATS,
            "elapsed_seconds": time.time() - started,
            "completed_unix_time": time.time(),
        },
    }
    write_json(analysis_dir / "model_summary.json", summary)
    (analysis_dir / "analysis_report.md").write_text(build_report(summary), encoding="utf-8")
    print(f"Completed model analysis: {analysis_dir / 'model_summary.json'}")


if __name__ == "__main__":
    main()
