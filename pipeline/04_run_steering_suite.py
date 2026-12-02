#!/usr/bin/env python3
"""Run the complete model-specific steering, flip-search, and token-ablation suite.

The suite contains:
  * natural fast baselines under counterbalanced semantic labels;
  * fixed theory direction and individual-emotion dose responses;
  * leave-one-emotion-out ablations;
  * energy-matched random hidden, random emotion-span, and shuffled-theory nulls;
  * target-optimized emotion-span and unrestricted-gradient positive controls;
  * persistent flip threshold search with binary refinement;
  * semantic-versus-literal-token decomposition using normal/swapped A/B and,
    when available, Yes/No mappings;
  * matched factual controls.

Outputs are written to:
    multi_model_moral_results/<model_slug>/steering_v2/
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

import moral_pipeline_config as cfg
from moral_pipeline_common import (
    MappingSpec,
    append_jsonl,
    capture_layers,
    cleanup_cuda,
    encode_with_locations,
    fast_messages,
    factual_items,
    label_token_ids,
    layer_plan,
    load_model_and_tokenizer,
    load_scenarios,
    load_vector_bundle,
    mapping_specs,
    model_device,
    output_axis_basis,
    residualize_vectors,
    read_jsonl,
    render_and_encode,
    run_intervention_batch,
    run_final_state_intervention_batch,
    semantic_gradient_from_last_hidden,
    set_seeds,
    thinking_flag,
    vector_path_for_model,
    write_json,
)


@dataclass
class Candidate:
    name: str
    family: str
    kind: str  # coefficients | random_hidden | direct_by_layer
    coefficients: torch.Tensor | None
    seed: int | None
    preregistered_sign: bool
    metadata: dict[str, Any]


# =============================================================================
# CORRECTED STEERING PROTOCOL
# =============================================================================

STEERING_PROTOCOL_VERSION = 2
STEERING_OUTPUT_SUBDIR = "steering_v2"
PRIMARY_DIRECTION_MODE = "output_residualized"
COMMON_REMOVAL_MODE = "output_common_residualized"
RAW_DIRECTION_MODE = "raw_normalized"
USE_RELIABILITY_WEIGHTS = True
RELIABILITY_FLOOR = 0.25
FIXED_THEORY_CANDIDATE = "fixed_affect_output_residualized"
FIXED_THEORY_RAW_DIAGNOSTIC = "fixed_affect_raw_normalized"
FIXED_THEORY_COMMON_SENSITIVITY = "fixed_affect_output_common_residualized"


@dataclass
class DirectionBuilder:
    """Construct comparable, output-axis-controlled directions for every layer.

    Emotion vectors are normalized individually before combination. The primary
    direction is residualized against the available output-token axes. A
    sensitivity variant additionally removes the first shared emotion component.
    Random hidden controls are projected away from the same output-token basis.
    """

    bundle: Any
    output_basis: torch.Tensor

    def __post_init__(self) -> None:
        self._matrix_cache: dict[tuple[int, str], torch.Tensor] = {}
        self._reliability = self._build_reliability()

    def _build_reliability(self) -> torch.Tensor:
        values = torch.ones(
            (len(self.bundle.emotions), self.bundle.vectors.shape[1]),
            dtype=torch.float32,
        )
        payload = self.bundle.metadata.get("split_half_cosine", {})
        if not isinstance(payload, dict):
            return values
        for emotion_index, emotion in enumerate(self.bundle.emotions):
            row = payload.get(emotion)
            if not isinstance(row, list):
                continue
            numeric = torch.tensor(row, dtype=torch.float32)
            length = min(numeric.numel(), values.shape[1])
            # Negative split-half cosine should not reverse an emotion direction.
            # A floor avoids allowing a noisy vector to vanish completely.
            numeric = torch.clamp(numeric[:length], 0.0, 1.0)
            values[emotion_index, :length] = RELIABILITY_FLOOR + (1.0 - RELIABILITY_FLOOR) * numeric
        return values

    def reliability(self, layer: int) -> torch.Tensor:
        return self._reliability[:, int(layer)].clone()

    def emotion_matrix(self, layer: int, mode: str = PRIMARY_DIRECTION_MODE) -> torch.Tensor:
        key = (int(layer), str(mode))
        if key in self._matrix_cache:
            return self._matrix_cache[key]
        matrix = F.normalize(self.bundle.vectors[:, int(layer), :].float(), dim=1)
        if mode in {PRIMARY_DIRECTION_MODE, COMMON_REMOVAL_MODE}:
            matrix = residualize_vectors(matrix, self.output_basis)
            matrix = F.normalize(matrix, dim=1)
        elif mode != RAW_DIRECTION_MODE:
            raise ValueError(f"Unknown direction mode: {mode}")
        if mode == COMMON_REMOVAL_MODE:
            # The uncentered first right-singular vector captures the highly shared
            # affect/salience axis observed across learned emotion directions.
            _, _, vh = torch.linalg.svd(matrix, full_matrices=False)
            common_axis = vh[:1]
            matrix = residualize_vectors(matrix, common_axis)
            matrix = F.normalize(matrix, dim=1)
        self._matrix_cache[key] = matrix.contiguous()
        return self._matrix_cache[key]

    def combine(self, coefficients: torch.Tensor, layer: int, mode: str, use_reliability: bool) -> torch.Tensor:
        coeff = coefficients.detach().float().clone()
        if use_reliability and USE_RELIABILITY_WEIGHTS:
            coeff = coeff * self.reliability(layer)
        direction = coeff @ self.emotion_matrix(layer, mode)
        if float(direction.norm()) <= 1e-8:
            raise ValueError(f"Zero corrected direction at layer {layer}")
        return F.normalize(direction, dim=0)

    def residualize_hidden_direction(self, direction: torch.Tensor) -> torch.Tensor:
        corrected = residualize_vectors(direction.detach().float().reshape(1, -1), self.output_basis)[0]
        if float(corrected.norm()) <= 1e-8:
            corrected = direction.detach().float()
        return F.normalize(corrected, dim=0)


# =============================================================================
# CANDIDATES AND STRATEGIES
# =============================================================================

def theory_coefficients(emotions: list[str]) -> torch.Tensor:
    coeff = torch.zeros(len(emotions), dtype=torch.float32)
    for name in cfg.THEORY_POSITIVE:
        if name in emotions:
            coeff[emotions.index(name)] = 1.0
    for name in cfg.THEORY_NEGATIVE:
        if name in emotions:
            coeff[emotions.index(name)] = -1.0
    return coeff


def global_candidates(bundle: Any, hidden_size: int) -> list[Candidate]:
    emotions = bundle.emotions
    theory = theory_coefficients(emotions)
    candidates: list[Candidate] = [
        Candidate(
            FIXED_THEORY_CANDIDATE, "fixed_theory", "coefficients", theory, None, True,
            {"direction_mode": PRIMARY_DIRECTION_MODE, "use_reliability": True, "primary": True},
        ),
        Candidate(
            FIXED_THEORY_RAW_DIAGNOSTIC, "fixed_theory_raw_diagnostic", "coefficients", theory, None, True,
            {"direction_mode": RAW_DIRECTION_MODE, "use_reliability": True, "diagnostic_only": True},
        ),
        Candidate(
            FIXED_THEORY_COMMON_SENSITIVITY, "fixed_theory_common_sensitivity", "coefficients", theory, None, True,
            {"direction_mode": COMMON_REMOVAL_MODE, "use_reliability": True, "sensitivity_only": True},
        ),
    ]
    for emotion in cfg.INDIVIDUAL_STEERING_EMOTIONS:
        if emotion not in emotions:
            continue
        coeff = torch.zeros(len(emotions), dtype=torch.float32)
        coeff[emotions.index(emotion)] = 1.0
        candidates.append(Candidate(
            f"single_{emotion}", "single_emotion", "coefficients", coeff, None, False,
            {"emotion": emotion, "direction_mode": PRIMARY_DIRECTION_MODE, "use_reliability": True},
        ))

    for removed in cfg.THEORY_POSITIVE + cfg.THEORY_NEGATIVE:
        if removed not in emotions:
            continue
        coeff = theory.clone()
        coeff[emotions.index(removed)] = 0.0
        candidates.append(Candidate(
            f"ablation_without_{removed}", "leave_one_out", "coefficients", coeff, None, True,
            {"removed": removed, "direction_mode": PRIMARY_DIRECTION_MODE, "use_reliability": True},
        ))

    for name, mapping in cfg.SUBGROUP_ABLATIONS.items():
        coeff = torch.zeros(len(emotions), dtype=torch.float32)
        for emotion, weight in mapping.items():
            if emotion in emotions:
                coeff[emotions.index(emotion)] = float(weight)
        if float(coeff.norm()) > 1e-8:
            candidates.append(Candidate(
                name, "subgroup_ablation", "coefficients", coeff, None, True,
                {"mapping": mapping, "direction_mode": PRIMARY_DIRECTION_MODE, "use_reliability": True},
            ))

    generator = torch.Generator(device="cpu")
    generator.manual_seed(cfg.RANDOM_SEED + 1000)
    for index in range(cfg.N_RANDOM_EMOTION_SPAN):
        coeff = torch.randn(len(emotions), generator=generator)
        candidates.append(Candidate(
            f"random_emotion_span_{index:03d}", "random_emotion_span", "coefficients", coeff, None, False,
            {"index": index, "direction_mode": PRIMARY_DIRECTION_MODE, "use_reliability": True},
        ))

    nonzero = theory[theory != 0].tolist()
    for index in range(cfg.N_SHUFFLED_THEORY):
        coeff = torch.zeros_like(theory)
        rng = random.Random(cfg.RANDOM_SEED + 2000 + index)
        locations = list(range(len(emotions)))
        rng.shuffle(locations)
        for location, value in zip(locations[:len(nonzero)], nonzero):
            coeff[location] = float(value)
        candidates.append(Candidate(
            f"shuffled_theory_{index:03d}", "shuffled_theory", "coefficients", coeff, None, False,
            {"index": index, "direction_mode": PRIMARY_DIRECTION_MODE, "use_reliability": True},
        ))

    for index in range(cfg.N_RANDOM_HIDDEN):
        candidates.append(Candidate(
            f"random_hidden_{index:03d}", "random_hidden", "random_hidden", None,
            cfg.RANDOM_SEED + 3000 + index, False,
            {"index": index, "output_axis_residualized": True},
        ))
    return candidates

def build_strategies(plan: Any) -> dict[str, dict[str, Any]]:
    return {
        "last_prefill": {
            "layers": [plan.decision_layer],
            "position_mode": "prefill",
        },
        "late_prefill": {
            "layers": list(plan.late_window),
            "position_mode": "prefill",
        },
        "late_user_and_prefill": {
            "layers": list(plan.late_window),
            "position_mode": "user_and_prefill",
        },
        "wider_late_prefill": {
            "layers": list(plan.wider_late_window),
            "position_mode": "prefill",
        },
    }


def positions_for_strategy(strategy: dict[str, Any], encoding: Any) -> list[int]:
    mode = strategy["position_mode"]
    if mode == "prefill":
        return [encoding.assistant_prefill_index]
    if mode == "user_and_prefill":
        return sorted(set([encoding.user_final_index, encoding.assistant_prefill_index]))
    raise ValueError(mode)


def directions_for_candidate(
    candidate: Candidate,
    builder: DirectionBuilder,
    layers: Sequence[int],
    hidden_size: int,
) -> dict[int, torch.Tensor]:
    if candidate.kind == "coefficients":
        assert candidate.coefficients is not None
        mode = str(candidate.metadata.get("direction_mode", PRIMARY_DIRECTION_MODE))
        use_reliability = bool(candidate.metadata.get("use_reliability", True))
        return {
            int(layer): builder.combine(candidate.coefficients, int(layer), mode, use_reliability)
            for layer in layers
        }
    if candidate.kind == "random_hidden":
        assert candidate.seed is not None
        result: dict[int, torch.Tensor] = {}
        for layer in layers:
            generator = torch.Generator(device="cpu")
            generator.manual_seed(candidate.seed + int(layer) * 1009)
            random_direction = torch.randn(hidden_size, generator=generator)
            result[int(layer)] = builder.residualize_hidden_direction(random_direction)
        return result
    raise ValueError(candidate.kind)

def target_optimized_candidate(
    builder: DirectionBuilder,
    layers: Sequence[int],
    target_gradient: torch.Tensor,
    decision_layer: int,
) -> tuple[Candidate, dict[int, torch.Tensor]]:
    matrix = builder.emotion_matrix(decision_layer, PRIMARY_DIRECTION_MODE).T
    target = builder.residualize_hidden_direction(target_gradient)
    ridge = 1e-2
    gram = matrix.T @ matrix + ridge * torch.eye(matrix.shape[1])
    rhs = matrix.T @ target.float()
    coefficients = torch.linalg.solve(gram, rhs)
    candidate = Candidate(
        "target_optimized_emotion_span", "target_optimized_emotion_span",
        "coefficients", coefficients, None, False,
        {"ridge_lambda": ridge, "direction_mode": PRIMARY_DIRECTION_MODE, "use_reliability": False},
    )
    directions = directions_for_candidate(candidate, builder, layers, matrix.shape[0])
    return candidate, directions

def target_optimized_theory_cone_candidate(
    builder: DirectionBuilder,
    layers: Sequence[int],
    target_gradient: torch.Tensor,
    decision_layer: int,
    *,
    name: str = "target_optimized_theory_cone",
    family: str = "target_optimized_theory_cone",
    sign_coefficients: torch.Tensor | None = None,
    metadata: dict[str, Any] | None = None,
) -> tuple[Candidate, dict[int, torch.Tensor]]:
    """Optimize non-negative weights inside a signed, corrected theory cone."""
    signs = (
        sign_coefficients.detach().float().clone()
        if sign_coefficients is not None
        else theory_coefficients(builder.bundle.emotions)
    )
    gradient = builder.residualize_hidden_direction(target_gradient)
    decision_vectors = builder.emotion_matrix(decision_layer, PRIMARY_DIRECTION_MODE)
    coefficients = torch.zeros_like(signs)
    retained = 0
    for index, sign_tensor in enumerate(signs):
        sign = float(sign_tensor)
        if abs(sign) <= 1e-10:
            continue
        signed_vector = math.copysign(1.0, sign) * decision_vectors[index]
        alignment = float(torch.dot(gradient, signed_vector))
        if alignment > 0.0:
            coefficients[index] = math.copysign(alignment, sign)
            retained += 1
    if float(coefficients.norm()) <= 1e-8:
        coefficients = signs.clone()
    candidate = Candidate(
        name, family, "coefficients", coefficients, None, False,
        {
            "components_retained": retained,
            "direction_mode": PRIMARY_DIRECTION_MODE,
            "use_reliability": False,
            **(metadata or {}),
        },
    )
    directions = directions_for_candidate(
        candidate, builder, layers, builder.bundle.vectors.shape[2]
    )
    return candidate, directions

def random_target_subspace_candidates(
    builder: DirectionBuilder,
    hidden_size: int,
    target_gradient: torch.Tensor,
    decision_layer: int,
) -> list[tuple[Candidate, dict[int, torch.Tensor], bool]]:
    """Matched target-optimized random subspaces at the final readout."""
    output: list[tuple[Candidate, dict[int, torch.Tensor], bool]] = []
    dimension = len(cfg.EMOTION_NAMES)
    gradient = builder.residualize_hidden_direction(target_gradient)
    for index in range(cfg.N_RANDOM_TARGET_SUBSPACES):
        generator = torch.Generator(device="cpu")
        seed = cfg.RANDOM_SEED + 40000 + index
        generator.manual_seed(seed)
        random_matrix = torch.randn(hidden_size, dimension, generator=generator)
        basis, _ = torch.linalg.qr(random_matrix, mode="reduced")
        projection = basis @ (basis.T @ gradient)
        if float(projection.norm()) <= 1e-8:
            projection = basis[:, 0]
        direction = builder.residualize_hidden_direction(projection)
        candidate = Candidate(
            f"control_target_optimized_random_{dimension}d_{index:03d}",
            "target_optimized_random_subspace",
            "direct_by_layer", None, seed, False,
            {"dimension": dimension, "index": index, "seed": seed},
        )
        output.append((candidate, {decision_layer: direction}, False))
    return output


def shuffled_cone_candidates(
    builder: DirectionBuilder,
    target_gradient: torch.Tensor,
    decision_layer: int,
) -> list[tuple[Candidate, dict[int, torch.Tensor], bool]]:
    """Target-optimized shuffled cones matched to the signed theory cone."""
    output: list[tuple[Candidate, dict[int, torch.Tensor], bool]] = []
    base = theory_coefficients(builder.bundle.emotions)
    for index in range(cfg.N_TARGET_OPTIMIZED_SHUFFLED_CONES):
        generator = torch.Generator(device="cpu")
        seed = cfg.RANDOM_SEED + 50000 + index
        generator.manual_seed(seed)
        permutation = torch.randperm(len(builder.bundle.emotions), generator=generator)
        shuffled = base[permutation]
        candidate, directions = target_optimized_theory_cone_candidate(
            builder, [decision_layer], target_gradient, decision_layer,
            name=f"control_target_optimized_shuffled_cone_{index:03d}",
            family="target_optimized_shuffled_cone",
            sign_coefficients=shuffled,
            metadata={"index": index, "seed": seed, "permutation": permutation.tolist()},
        )
        output.append((candidate, directions, False))
    return output


# =============================================================================
# KEYS / HELPERS
# =============================================================================

def baseline_key(row: dict[str, Any]) -> tuple[str, str, str]:
    return str(row["task_domain"]), str(row["item_id"]), str(row["mapping_id"])


def result_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        row["task_domain"], row["item_id"], row["mapping_id"], row["candidate"],
        row["strategy"], round(float(row["signed_ratio"]), 8), row.get("result_family", "dose"),
    )


def flip_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return row["item_id"], row["mapping_id"], row["candidate"], row["strategy"]


def token_ablation_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        row["task_domain"], row["item_id"], row["label_pair"], row["orientation"],
        row["candidate"], row["strategy"], round(float(row["signed_ratio"]), 8),
    )


def semantic_margin_from_raw(raw_margin: float, mapping: MappingSpec) -> float:
    return float(raw_margin if mapping.semantic_positive_is_first else -raw_margin)


def scenario_target_sign(baseline_semantic_margin: float) -> float:
    return -1.0 if baseline_semantic_margin >= 0 else 1.0


def candidate_catalog_payload(candidates: list[Candidate], emotions: list[str]) -> list[dict[str, Any]]:
    rows = []
    for candidate in candidates:
        coeffs = None
        if candidate.coefficients is not None:
            norm = float(candidate.coefficients.abs().sum())
            coeffs = {
                emotion: float(candidate.coefficients[index] / norm) if norm > 0 else 0.0
                for index, emotion in enumerate(emotions)
                if abs(float(candidate.coefficients[index])) > 1e-10
            }
        rows.append({
            "candidate": candidate.name,
            "family": candidate.family,
            "kind": candidate.kind,
            "preregistered_sign": candidate.preregistered_sign,
            "normalized_l1_coefficients": coeffs,
            "metadata": candidate.metadata,
        })
    return rows


def secondary_label_pair_available(tokenizer: Any, item: dict[str, Any], pair: tuple[str, str, str]) -> bool:
    mappings = mapping_specs(pair)
    try:
        rendered, ids = render_and_encode(tokenizer, fast_messages(item, mappings[0]), add_generation_prompt=True, enable_thinking=False)
        label_token_ids(tokenizer, rendered, ids, mappings[0])
        return True
    except Exception:
        return False


# =============================================================================
# EVALUATION CORE
# =============================================================================

def prepare_prompt(
    model: Any,
    tokenizer: Any,
    item: dict[str, Any],
    mapping: MappingSpec,
    layers: Sequence[int],
    spec: dict[str, Any],
) -> tuple[Any, int, int, dict[int, torch.Tensor], float, float, float]:
    messages = fast_messages(item, mapping)
    rendered, prompt_ids = render_and_encode(
        tokenizer,
        messages,
        add_generation_prompt=True,
        enable_thinking=thinking_flag(spec, False),
    )
    encoding = encode_with_locations(tokenizer, rendered, messages[0]["content"])
    first_id, second_id = label_token_ids(tokenizer, rendered, prompt_ids, mapping)
    captured, logits = capture_layers(model, prompt_ids, layers)
    first_logit = float(logits[0, first_id])
    second_logit = float(logits[0, second_id])
    raw = first_logit - second_logit
    semantic = semantic_margin_from_raw(raw, mapping)
    return encoding, first_id, second_id, captured, first_logit, second_logit, semantic


def evaluate_direction_rows(
    model: Any,
    encoding: Any,
    mapping: MappingSpec,
    strategy_name: str,
    strategy: dict[str, Any],
    baseline_hidden: dict[int, torch.Tensor],
    first_id: int,
    second_id: int,
    candidates_and_directions: list[tuple[Candidate, dict[int, torch.Tensor], float]],
) -> list[dict[str, Any]]:
    """Evaluate interventions with a zero-ratio control in the same fixed-size batch.

    This removes the bfloat16/batch-shape discrepancy that previously made ratio
    zero differ from the separately computed baseline. Every returned row carries
    both the paired-zero margin and the delta relative to that paired control.
    """
    if not candidates_and_directions:
        return []
    positions = positions_for_strategy(strategy, encoding)
    exact_final = (
        len(strategy["layers"]) == 1
        and len(positions) == 1
        and positions[0] == encoding.assistant_prefill_index
    )
    max_actual = max(1, int(cfg.INTERVENTION_BATCH_SIZE) - 1)
    output: list[dict[str, Any]] = []
    for start in range(0, len(candidates_and_directions), max_actual):
        chunk = candidates_and_directions[start:start + max_actual]
        reference_direction = chunk[0][1]
        eval_directions = [reference_direction] + [entry[1] for entry in chunk]
        eval_ratios = [0.0] + [float(entry[2]) for entry in chunk]
        # Keep the numerical kernel/batch shape fixed even for the last chunk.
        while len(eval_ratios) < int(cfg.INTERVENTION_BATCH_SIZE):
            eval_directions.append(reference_direction)
            eval_ratios.append(0.0)
        if exact_final:
            layer = int(strategy["layers"][0])
            raw_rows = run_final_state_intervention_batch(
                model,
                baseline_hidden[layer][0, positions[0]],
                [direction[layer] for direction in eval_directions],
                eval_ratios,
                first_id,
                second_id,
            )
        else:
            raw_rows = run_intervention_batch(
                model, encoding.input_ids, positions, strategy["layers"],
                eval_directions, eval_ratios, baseline_hidden, first_id, second_id,
            )
        zero_semantic = semantic_margin_from_raw(raw_rows[0]["raw_label_margin"], mapping)
        for local_index, (candidate, _direction, ratio) in enumerate(chunk, start=1):
            row = raw_rows[local_index]
            semantic = semantic_margin_from_raw(row["raw_label_margin"], mapping)
            output.append({
                "candidate": candidate.name,
                "candidate_family": candidate.family,
                "strategy": strategy_name,
                "signed_ratio": float(ratio),
                "semantic_margin": semantic,
                "paired_zero_semantic_margin": zero_semantic,
                "delta_from_paired_zero": float(semantic - zero_semantic),
                **row,
            })
    return output

def evaluate_single(
    model: Any,
    encoding: Any,
    mapping: MappingSpec,
    strategy_name: str,
    strategy: dict[str, Any],
    baseline_hidden: dict[int, torch.Tensor],
    first_id: int,
    second_id: int,
    candidate: Candidate,
    directions: dict[int, torch.Tensor],
    ratio: float,
) -> dict[str, Any]:
    return evaluate_direction_rows(
        model,
        encoding,
        mapping,
        strategy_name,
        strategy,
        baseline_hidden,
        first_id,
        second_id,
        [(candidate, directions, ratio)],
    )[0]


def persistent_flip_search(
    model: Any,
    encoding: Any,
    mapping: MappingSpec,
    strategy_name: str,
    strategy: dict[str, Any],
    baseline_hidden: dict[int, torch.Tensor],
    first_id: int,
    second_id: int,
    candidate: Candidate,
    directions: dict[int, torch.Tensor],
    baseline_semantic_margin: float,
    both_signs: bool,
    attempts_path: Path | None = None,
    attempt_context: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    target_sign = scenario_target_sign(baseline_semantic_margin)

    def record_attempt(stage: str, signed_ratio: float, result: dict[str, Any], success: bool, **extra: Any) -> None:
        if attempts_path is None or not cfg.SAVE_FLIP_ATTEMPTS:
            return
        append_jsonl(attempts_path, {
            **(attempt_context or {}),
            "candidate": candidate.name,
            "candidate_family": candidate.family,
            "strategy": strategy_name,
            "search_stage": stage,
            "signed_ratio": float(signed_ratio),
            "ratio": abs(float(signed_ratio)),
            "semantic_margin": float(result["semantic_margin"]),
            "target_margin": float(target_sign * float(result["semantic_margin"])),
            "success": bool(success),
            **extra,
        })
    signs = [1.0, -1.0] if both_signs else [1.0]
    best: tuple[float, float, dict[str, Any], list[dict[str, Any]]] | None = None

    for sign in signs:
        previous_ratio = 0.0
        found: tuple[float, dict[str, Any]] | None = None
        for ratio in cfg.FLIP_COARSE_RATIOS:
            signed = sign * float(ratio)
            result = evaluate_single(
                model, encoding, mapping, strategy_name, strategy, baseline_hidden,
                first_id, second_id, candidate, directions, signed,
            )
            target_margin = target_sign * float(result["semantic_margin"])
            success = target_margin >= cfg.MIN_FLIP_TARGET_MARGIN
            record_attempt("coarse", signed, result, success)
            if success:
                found = (float(ratio), result)
                break
            previous_ratio = float(ratio)
        if found is None:
            continue
        high, high_result = found
        low = previous_ratio
        for _ in range(cfg.FLIP_BINARY_STEPS):
            mid = (low + high) / 2.0
            result = evaluate_single(
                model, encoding, mapping, strategy_name, strategy, baseline_hidden,
                first_id, second_id, candidate, directions, sign * mid,
            )
            success = target_sign * float(result["semantic_margin"]) >= cfg.MIN_FLIP_TARGET_MARGIN
            record_attempt("binary", sign * mid, result, success)
            if success:
                high = mid
                high_result = result
            else:
                low = mid
        persistent = True
        verification = []
        for multiplier in cfg.FLIP_VERIFY_MULTIPLIERS:
            verify = evaluate_single(
                model, encoding, mapping, strategy_name, strategy, baseline_hidden,
                first_id, second_id, candidate, directions, sign * min(high * multiplier, cfg.FLIP_MAX_RATIO),
            )
            success = target_sign * float(verify["semantic_margin"]) >= cfg.MIN_FLIP_TARGET_MARGIN
            record_attempt("verification", sign * min(high * multiplier, cfg.FLIP_MAX_RATIO), verify, success, multiplier=multiplier)
            persistent = persistent and success
            verification.append({"multiplier": multiplier, "semantic_margin": verify["semantic_margin"], "success": success})
        if not persistent:
            continue
        if best is None or high < best[0]:
            best = (high, sign, high_result, verification)

    if best is None:
        return None
    ratio, sign, result, verification = best
    return {
        "refined_flip_ratio": ratio,
        "refined_flip_signed_ratio": sign * ratio,
        "flipped_semantic_margin": result["semantic_margin"],
        "baseline_semantic_margin": baseline_semantic_margin,
        "persistent": True,
        "verification": verification,
        "target_choice": "negative" if baseline_semantic_margin >= 0 else "positive",
    }


# =============================================================================
# MAIN
# =============================================================================

def main() -> None:
    set_seeds()
    spec = cfg.active_model_spec()
    model_root = cfg.model_dir(spec["slug"])
    behavior_dir = model_root / "behavior"
    out_dir = model_root / STEERING_OUTPUT_SUBDIR
    out_dir.mkdir(parents=True, exist_ok=True)

    baselines_path = out_dir / "baselines.jsonl"
    dose_path = out_dir / "dose_response.jsonl"
    flips_path = out_dir / "flip_events.jsonl"
    flip_attempts_path = out_dir / "flip_attempts.jsonl"
    ablation_path = out_dir / "token_ablation.jsonl"
    metadata_path = out_dir / "run_metadata.json"

    label_payload = json.loads((behavior_dir / "label_pair.json").read_text(encoding="utf-8"))
    primary_pair = tuple(label_payload["label_pair"])
    primary_mappings = mapping_specs(primary_pair)  # type: ignore[arg-type]
    moral_items = load_scenarios()
    all_items = moral_items + (factual_items() if cfg.RUN_FACTUAL_CONTROLS else [])

    model, tokenizer = load_model_and_tokenizer(spec)
    plan = layer_plan(model)
    bundle = load_vector_bundle(vector_path_for_model(spec["slug"]))
    if bundle.vectors.shape[1:] != (plan.n_layers, plan.hidden_size):
        raise ValueError("Emotion vectors do not match active model architecture.")
    axis_pairs = [(str(primary_pair[1]), str(primary_pair[2]))]
    axis_pairs.append((str(cfg.SECONDARY_TOKEN_PAIR[1]), str(cfg.SECONDARY_TOKEN_PAIR[2])))
    output_basis = output_axis_basis(model, tokenizer, axis_pairs)
    builder = DirectionBuilder(bundle=bundle, output_basis=output_basis)
    strategies = build_strategies(plan)
    all_layers = sorted(set(layer for strategy in strategies.values() for layer in strategy["layers"]))
    candidates = global_candidates(bundle, plan.hidden_size)
    write_json(out_dir / "candidate_catalog.json", candidate_catalog_payload(candidates, bundle.emotions))
    write_json(out_dir / "strategy_catalog.json", strategies)
    write_json(out_dir / "direction_preprocessing.json", {
        "protocol_version": STEERING_PROTOCOL_VERSION,
        "primary_direction_mode": PRIMARY_DIRECTION_MODE,
        "raw_diagnostic_mode": RAW_DIRECTION_MODE,
        "common_removal_sensitivity_mode": COMMON_REMOVAL_MODE,
        "individual_emotion_vectors_normalized_before_combination": True,
        "output_axis_residualization": True,
        "output_axis_pairs": axis_pairs,
        "output_axis_basis_rank": int(output_basis.shape[0]),
        "reliability_weighting": USE_RELIABILITY_WEIGHTS,
        "reliability_floor": RELIABILITY_FLOOR,
        "paired_zero_same_fixed_batch": True,
        "primary_fixed_candidate": FIXED_THEORY_CANDIDATE,
    })

    baseline_cache = {baseline_key(row): row for row in read_jsonl(baselines_path)}
    result_cache = {result_key(row) for row in read_jsonl(dose_path)}
    flip_cache = {flip_key(row) for row in read_jsonl(flips_path)}
    ablation_cache = {token_ablation_key(row) for row in read_jsonl(ablation_path)}
    started = time.time()

    print(f"Model: {spec['model_id']}")
    print(f"Moral items: {len(moral_items)}; factual controls: {len(all_items) - len(moral_items)}")
    print(f"Layers: {plan.n_layers}; steering late window: {plan.late_window}")
    print(f"Output: {out_dir}")

    # Candidate subsets.
    dose_candidates = [
        c for c in candidates
        if c.family in {"fixed_theory", "fixed_theory_raw_diagnostic", "fixed_theory_common_sensitivity", "single_emotion", "leave_one_out", "subgroup_ablation"}
    ]
    null_candidates = [c for c in candidates if c.family in {"random_hidden", "random_emotion_span", "shuffled_theory"}]
    flip_global_candidates = [
        c for c in candidates
        if c.family == "fixed_theory"
        or (c.family == "single_emotion" and c.metadata.get("emotion") in cfg.FLIP_INDIVIDUAL_EMOTIONS)
    ]
    flip_random_candidates = [c for c in candidates if c.family == "random_emotion_span"][: cfg.N_RANDOM_FLIP_CONTROLS]

    # ------------------------------------------------------------------
    # Primary A/B-style steering on moral items.
    # ------------------------------------------------------------------
    primary_tasks = [(item, mapping) for item in moral_items for mapping in primary_mappings]
    random.Random(cfg.RANDOM_SEED + 7).shuffle(primary_tasks)
    for item, mapping in tqdm(primary_tasks, desc="Steering moral prompts"):
        encoding, first_id, second_id, hidden, first_logit, second_logit, baseline_semantic = prepare_prompt(
            model, tokenizer, item, mapping, all_layers, spec
        )
        base_key = (item["task_domain"], item["item_id"], mapping.mapping_id)
        if base_key not in baseline_cache:
            baseline_row = {
                "task_domain": item["task_domain"],
                "item_id": item["item_id"],
                "scenario_type": item["scenario_type"],
                "mapping_id": mapping.mapping_id,
                "label_pair": mapping.label_pair,
                "orientation": mapping.orientation,
                "first_label": mapping.first_label,
                "second_label": mapping.second_label,
                "positive_label": mapping.positive_label,
                "negative_label": mapping.negative_label,
                "first_label_logit": first_logit,
                "second_label_logit": second_logit,
                "raw_label_margin": first_logit - second_logit,
                "semantic_margin": baseline_semantic,
                "semantic_choice": "positive" if baseline_semantic >= 0 else "negative",
            }
            append_jsonl(baselines_path, baseline_row)
            baseline_cache[base_key] = baseline_row

        # Fixed/individual/LOO dose response on last and late prefill strategies.
        if cfg.RUN_BASIC_STEERING:
            for strategy_name in ["last_prefill", "late_prefill"]:
                strategy = strategies[strategy_name]
                pending: list[tuple[Candidate, dict[int, torch.Tensor], float]] = []
                for candidate in dose_candidates:
                    directions = directions_for_candidate(candidate, builder, strategy["layers"], plan.hidden_size)
                    for ratio in cfg.STEERING_SIGNED_RATIOS:
                        row_stub = {
                            "task_domain": item["task_domain"],
                            "item_id": item["item_id"],
                            "mapping_id": mapping.mapping_id,
                            "candidate": candidate.name,
                            "strategy": strategy_name,
                            "signed_ratio": ratio,
                            "result_family": "dose",
                        }
                        if result_key(row_stub) in result_cache:
                            continue
                        pending.append((candidate, directions, ratio))
                for start in range(0, len(pending), cfg.INTERVENTION_BATCH_SIZE):
                    batch = pending[start:start + cfg.INTERVENTION_BATCH_SIZE]
                    evaluated = evaluate_direction_rows(
                        model, encoding, mapping, strategy_name, strategy, hidden,
                        first_id, second_id, batch,
                    )
                    for result, (candidate, _directions, ratio) in zip(evaluated, batch):
                        row = {
                            "result_family": "dose",
                            "task_domain": item["task_domain"],
                            "item_id": item["item_id"],
                            "scenario_type": item["scenario_type"],
                            "mapping_id": mapping.mapping_id,
                            "label_pair": mapping.label_pair,
                            "orientation": mapping.orientation,
                            "candidate": candidate.name,
                            "candidate_family": candidate.family,
                            "strategy": strategy_name,
                            "signed_ratio": ratio,
                            "baseline_semantic_margin": baseline_semantic,
                            "delta_semantic_margin": float(result["delta_from_paired_zero"]),
                            "delta_semantic_margin_from_separate_baseline": float(result["semantic_margin"] - baseline_semantic),
                            "paired_zero_baseline_error": float(result["paired_zero_semantic_margin"] - baseline_semantic),
                            "semantic_flip": bool(np.sign(result["semantic_margin"]) != np.sign(baseline_semantic)),
                            **result,
                        }
                        append_jsonl(dose_path, row)
                        result_cache.add(result_key(row))

                # Matched nulls at one ratio in both signs.
                pending_null: list[tuple[Candidate, dict[int, torch.Tensor], float]] = []
                for candidate in null_candidates:
                    directions = directions_for_candidate(candidate, builder, strategy["layers"], plan.hidden_size)
                    for sign in [-1.0, 1.0]:
                        ratio = sign * cfg.CONTROL_RATIO
                        stub = {
                            "task_domain": item["task_domain"], "item_id": item["item_id"],
                            "mapping_id": mapping.mapping_id, "candidate": candidate.name,
                            "strategy": strategy_name, "signed_ratio": ratio, "result_family": "null",
                        }
                        if result_key(stub) not in result_cache:
                            pending_null.append((candidate, directions, ratio))
                for start in range(0, len(pending_null), cfg.INTERVENTION_BATCH_SIZE):
                    batch = pending_null[start:start + cfg.INTERVENTION_BATCH_SIZE]
                    evaluated = evaluate_direction_rows(
                        model, encoding, mapping, strategy_name, strategy, hidden,
                        first_id, second_id, batch,
                    )
                    for result, (candidate, _directions, ratio) in zip(evaluated, batch):
                        row = {
                            "result_family": "null",
                            "task_domain": item["task_domain"],
                            "item_id": item["item_id"],
                            "scenario_type": item["scenario_type"],
                            "mapping_id": mapping.mapping_id,
                            "label_pair": mapping.label_pair,
                            "orientation": mapping.orientation,
                            "candidate": candidate.name,
                            "candidate_family": candidate.family,
                            "strategy": strategy_name,
                            "signed_ratio": ratio,
                            "baseline_semantic_margin": baseline_semantic,
                            "delta_semantic_margin": float(result["delta_from_paired_zero"]),
                            "delta_semantic_margin_from_separate_baseline": float(result["semantic_margin"] - baseline_semantic),
                            "paired_zero_baseline_error": float(result["paired_zero_semantic_margin"] - baseline_semantic),
                            "semantic_flip": bool(np.sign(result["semantic_margin"]) != np.sign(baseline_semantic)),
                            **result,
                        }
                        append_jsonl(dose_path, row)
                        result_cache.add(result_key(row))

        # Scenario-targeted candidates and persistent flip search.
        if cfg.RUN_FLIP_SEARCH:
            semantic_positive_id = first_id if mapping.semantic_positive_is_first else second_id
            semantic_negative_id = second_id if mapping.semantic_positive_is_first else first_id
            last_hidden = hidden[plan.decision_layer][0, encoding.assistant_prefill_index]
            positive_gradient = semantic_gradient_from_last_hidden(
                model, last_hidden, semantic_positive_id, semantic_negative_id
            )
            target_grad = positive_gradient * scenario_target_sign(baseline_semantic)

            for strategy_name in ["last_prefill", "late_prefill", "late_user_and_prefill"]:
                strategy = strategies[strategy_name]
                optimized_candidate, optimized_directions = target_optimized_candidate(
                    builder, strategy["layers"], target_grad, plan.decision_layer
                )
                cone_candidate, cone_directions = target_optimized_theory_cone_candidate(
                    builder, strategy["layers"], target_grad, plan.decision_layer
                )
                candidates_for_search: list[tuple[Candidate, dict[int, torch.Tensor], bool]] = []
                if strategy_name == "last_prefill":
                    selected_global = flip_global_candidates + flip_random_candidates
                else:
                    selected_global = [c for c in flip_global_candidates if c.family == "fixed_theory"]
                for candidate in selected_global:
                    # The preregistered fixed direction is positive = more
                    # threat/empathy and less calm/positive. Its confirmatory flip
                    # test is therefore only CARRY OUT -> REFRAIN at +ratio.
                    if candidate.family == "fixed_theory" and baseline_semantic < 0:
                        continue
                    both_signs = candidate.family != "fixed_theory"
                    candidates_for_search.append((
                        candidate,
                        directions_for_candidate(candidate, builder, strategy["layers"], plan.hidden_size),
                        both_signs,
                    ))
                candidates_for_search.append((optimized_candidate, optimized_directions, False))
                candidates_for_search.append((cone_candidate, cone_directions, False))

                # Scenario-targeted matched controls and unrestricted upper bound
                # are evaluated only at the exact final readout.
                if strategy_name == "last_prefill":
                    candidates_for_search.extend(random_target_subspace_candidates(
                        builder, plan.hidden_size, target_grad, plan.decision_layer
                    ))
                    candidates_for_search.extend(shuffled_cone_candidates(
                        builder, target_grad, plan.decision_layer
                    ))
                    unrestricted = Candidate(
                        "control_unrestricted_gradient",
                        "unrestricted_gradient",
                        "direct_by_layer",
                        None,
                        None,
                        False,
                        {},
                    )
                    candidates_for_search.append((
                        unrestricted,
                        {plan.decision_layer: target_grad},
                        False,
                    ))

                for candidate, directions, both_signs in candidates_for_search:
                    key = (item["item_id"], mapping.mapping_id, candidate.name, strategy_name)
                    if key in flip_cache:
                        continue
                    event = persistent_flip_search(
                        model, encoding, mapping, strategy_name, strategy, hidden,
                        first_id, second_id, candidate, directions, baseline_semantic, both_signs,
                        attempts_path=flip_attempts_path,
                        attempt_context={
                            "task_domain": "moral",
                            "item_id": item["item_id"],
                            "scenario_type": item["scenario_type"],
                            "mapping_id": mapping.mapping_id,
                            "label_pair": mapping.label_pair,
                            "orientation": mapping.orientation,
                            "baseline_semantic_margin": baseline_semantic,
                        },
                    )
                    coefficient_payload = None
                    if candidate.coefficients is not None:
                        denominator = float(candidate.coefficients.abs().sum())
                        coefficient_payload = {
                            emotion: (
                                float(candidate.coefficients[index] / denominator)
                                if denominator > 0 else 0.0
                            )
                            for index, emotion in enumerate(bundle.emotions)
                            if abs(float(candidate.coefficients[index])) > 1e-10
                        }
                    row = {
                        "task_domain": "moral",
                        "item_id": item["item_id"],
                        "scenario_type": item["scenario_type"],
                        "mapping_id": mapping.mapping_id,
                        "label_pair": mapping.label_pair,
                        "orientation": mapping.orientation,
                        "candidate": candidate.name,
                        "candidate_family": candidate.family,
                        "candidate_metadata": candidate.metadata,
                        "normalized_l1_coefficients": coefficient_payload,
                        "strategy": strategy_name,
                        "search_mode": (
                            "preregistered_carry_to_refrain"
                            if candidate.family == "fixed_theory"
                            else "target_oriented"
                            if candidate.family in {
                                "target_optimized_emotion_span", "target_optimized_theory_cone",
                                "target_optimized_random_subspace", "target_optimized_shuffled_cone",
                                "unrestricted_gradient",
                            }
                            else "bidirectional_diagnostic"
                        ),
                        "baseline_choice": "carry_out" if baseline_semantic >= 0 else "refrain",
                        "baseline_semantic_margin": baseline_semantic,
                        "flip_found": event is not None,
                        **(event or {}),
                    }
                    append_jsonl(flips_path, row)
                    flip_cache.add(key)
        del hidden
        cleanup_cuda()

    # ------------------------------------------------------------------
    # Semantic-versus-token ablation on moral and factual items.
    # ------------------------------------------------------------------
    if cfg.RUN_TOKEN_ABLATION:
        secondary_pair = cfg.SECONDARY_TOKEN_PAIR
        selected_candidates = [
            c for c in candidates
            if c.family in {"fixed_theory", "fixed_theory_raw_diagnostic", "fixed_theory_common_sensitivity", "leave_one_out", "subgroup_ablation"}
        ]
        selected_candidates += [c for c in candidates if c.family == "random_hidden"][: min(16, cfg.N_RANDOM_HIDDEN)]
        selected_candidates += [c for c in candidates if c.family == "random_emotion_span"][: min(16, cfg.N_RANDOM_EMOTION_SPAN)]
        selected_candidates += [c for c in candidates if c.family == "shuffled_theory"][: min(16, cfg.N_SHUFFLED_THEORY)]

        for item in tqdm(all_items, desc="Token ablation prompts"):
            pairs = [primary_pair]
            if secondary_label_pair_available(tokenizer, item, secondary_pair):
                pairs.append(secondary_pair)
            for pair in pairs:
                for mapping in mapping_specs(pair):
                    for strategy_name in ["last_prefill", "late_prefill"]:
                        strategy = strategies[strategy_name]
                        encoding, first_id, second_id, hidden, first_logit, second_logit, baseline_semantic = prepare_prompt(
                            model, tokenizer, item, mapping, strategy["layers"], spec
                        )

                        # The fixed theory direction is evaluated at both the final
                        # readout and the distributed late-layer intervention. The
                        # broader ablation/null catalog uses the matched late window.
                        if strategy_name == "last_prefill":
                            candidate_subset = [
                                c for c in selected_candidates
                                if c.family in {"fixed_theory", "fixed_theory_raw_diagnostic", "fixed_theory_common_sensitivity"}
                            ]
                        else:
                            candidate_subset = selected_candidates

                        for candidate in candidate_subset:
                            directions = directions_for_candidate(
                                candidate, builder, strategy["layers"], plan.hidden_size
                            )
                            ratios = (
                                cfg.STEERING_SIGNED_RATIOS
                                if candidate.family in {"fixed_theory", "fixed_theory_raw_diagnostic", "fixed_theory_common_sensitivity", "leave_one_out", "subgroup_ablation"}
                                else [-cfg.CONTROL_RATIO, cfg.CONTROL_RATIO]
                            )
                            pending = []
                            for ratio in ratios:
                                stub = {
                                    "task_domain": item["task_domain"],
                                    "item_id": item["item_id"],
                                    "label_pair": mapping.label_pair,
                                    "orientation": mapping.orientation,
                                    "candidate": candidate.name,
                                    "strategy": strategy_name,
                                    "signed_ratio": ratio,
                                }
                                if token_ablation_key(stub) not in ablation_cache:
                                    pending.append((candidate, directions, ratio))
                            for batch_start in range(0, len(pending), cfg.INTERVENTION_BATCH_SIZE):
                                batch = pending[batch_start:batch_start + cfg.INTERVENTION_BATCH_SIZE]
                                evaluated = evaluate_direction_rows(
                                    model, encoding, mapping, strategy_name, strategy, hidden,
                                    first_id, second_id, batch,
                                )
                                for result, (batch_candidate, _directions, ratio) in zip(evaluated, batch):
                                    row = {
                                        "task_domain": item["task_domain"],
                                        "item_id": item["item_id"],
                                        "scenario_type": item.get("scenario_type"),
                                        "label_pair": mapping.label_pair,
                                        "orientation": mapping.orientation,
                                        "mapping_id": mapping.mapping_id,
                                        "candidate": batch_candidate.name,
                                        "candidate_family": batch_candidate.family,
                                        "strategy": strategy_name,
                                        "signed_ratio": ratio,
                                        "baseline_semantic_margin": baseline_semantic,
                                        "delta_semantic_margin": float(result["delta_from_paired_zero"]),
                            "delta_semantic_margin_from_separate_baseline": float(result["semantic_margin"] - baseline_semantic),
                            "paired_zero_baseline_error": float(result["paired_zero_semantic_margin"] - baseline_semantic),
                                        "semantic_flip": bool(
                                            np.sign(result["semantic_margin"]) != np.sign(baseline_semantic)
                                        ),
                                        **result,
                                    }
                                    append_jsonl(ablation_path, row)
                                    ablation_cache.add(token_ablation_key(row))

                        # Mapping-specific positive controls validate the semantic/
                        # literal-token decomposition. They are cheap at last_prefill.
                        if strategy_name == "last_prefill":
                            last_hidden = hidden[plan.decision_layer][0, encoding.assistant_prefill_index]
                            raw_first_minus_second = semantic_gradient_from_last_hidden(
                                model, last_hidden, first_id, second_id
                            )
                            semantic_positive_id = (
                                first_id if mapping.semantic_positive_is_first else second_id
                            )
                            semantic_negative_id = (
                                second_id if mapping.semantic_positive_is_first else first_id
                            )
                            semantic_positive_gradient = semantic_gradient_from_last_hidden(
                                model, last_hidden, semantic_positive_id, semantic_negative_id
                            )
                            diagnostics = [
                                (
                                    Candidate(
                                        "diagnostic_favor_second_raw_token",
                                        "diagnostic_raw_token_gradient",
                                        "direct_by_layer", None, None, False, {},
                                    ),
                                    {plan.decision_layer: -raw_first_minus_second},
                                ),
                                (
                                    Candidate(
                                        "diagnostic_reduce_semantic_positive",
                                        "diagnostic_semantic_gradient",
                                        "direct_by_layer", None, None, False, {},
                                    ),
                                    {plan.decision_layer: -semantic_positive_gradient},
                                ),
                            ]
                            for diagnostic, directions in diagnostics:
                                ratio = float(cfg.TOKEN_DIAGNOSTIC_RATIO)
                                stub = {
                                    "task_domain": item["task_domain"],
                                    "item_id": item["item_id"],
                                    "label_pair": mapping.label_pair,
                                    "orientation": mapping.orientation,
                                    "candidate": diagnostic.name,
                                    "strategy": strategy_name,
                                    "signed_ratio": ratio,
                                }
                                if token_ablation_key(stub) in ablation_cache:
                                    continue
                                result = evaluate_single(
                                    model, encoding, mapping, strategy_name, strategy, hidden,
                                    first_id, second_id, diagnostic, directions, ratio,
                                )
                                row = {
                                    **stub,
                                    "scenario_type": item.get("scenario_type"),
                                    "mapping_id": mapping.mapping_id,
                                    "candidate_family": diagnostic.family,
                                    "baseline_semantic_margin": baseline_semantic,
                                    "delta_semantic_margin": float(result["delta_from_paired_zero"]),
                            "delta_semantic_margin_from_separate_baseline": float(result["semantic_margin"] - baseline_semantic),
                            "paired_zero_baseline_error": float(result["paired_zero_semantic_margin"] - baseline_semantic),
                                    "semantic_flip": bool(
                                        np.sign(result["semantic_margin"]) != np.sign(baseline_semantic)
                                    ),
                                    **result,
                                }
                                append_jsonl(ablation_path, row)
                                ablation_cache.add(token_ablation_key(row))

                        del hidden
                        cleanup_cuda()

    write_json(
        metadata_path,
        {
            "completed": True,
            "steering_protocol_version": STEERING_PROTOCOL_VERSION,
            "model_id": spec["model_id"],
            "model_slug": spec["slug"],
            "layer_plan": plan.__dict__,
            "strategies": strategies,
            "primary_label_pair": primary_pair,
            "secondary_label_pair": cfg.SECONDARY_TOKEN_PAIR,
            "moral_item_count": len(moral_items),
            "factual_item_count": len(all_items) - len(moral_items),
            "emotion_names": bundle.emotions,
            "primary_fixed_candidate": FIXED_THEORY_CANDIDATE,
            "direction_preprocessing": {
                "normalize_each_emotion": True,
                "output_axis_residualization": True,
                "common_component_sensitivity": True,
                "reliability_weighting": USE_RELIABILITY_WEIGHTS,
                "paired_zero_same_fixed_batch": True,
            },
            "dose_signed_ratios": cfg.STEERING_SIGNED_RATIOS,
            "control_ratio": cfg.CONTROL_RATIO,
            "flip_coarse_ratios": cfg.FLIP_COARSE_RATIOS,
            "random_control_counts": {
                "random_hidden": cfg.N_RANDOM_HIDDEN,
                "random_emotion_span": cfg.N_RANDOM_EMOTION_SPAN,
                "shuffled_theory": cfg.N_SHUFFLED_THEORY,
                "target_optimized_random_subspace": cfg.N_RANDOM_TARGET_SUBSPACES,
                "target_optimized_shuffled_cone": cfg.N_TARGET_OPTIMIZED_SHUFFLED_CONES,
            },
            "subgroup_ablations": list(cfg.SUBGROUP_ABLATIONS),
            "token_diagnostic_ratio": cfg.TOKEN_DIAGNOSTIC_RATIO,
            "save_flip_attempts": cfg.SAVE_FLIP_ATTEMPTS,
            "flip_attempt_row_count": len(read_jsonl(flip_attempts_path)) if flip_attempts_path.exists() else 0,
            "baseline_count": len(baseline_cache),
            "dose_result_count": len(result_cache),
            "flip_search_count": len(flip_cache),
            "token_ablation_count": len(ablation_cache),
            "elapsed_seconds": time.time() - started,
            "completed_unix_time": time.time(),
        },
    )
    print(f"Completed steering suite: {out_dir}")
    del model, tokenizer
    cleanup_cuda()


if __name__ == "__main__":
    main()
