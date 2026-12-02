#!/usr/bin/env python3
"""Central configuration for the multi-model moral reasoning/emotion pipeline.

The user only needs to edit this file. The other scripts read the active model
from ``MORAL_MODEL_SLUG`` (set automatically by ``00_run_all_models.py``) or use
the first entry in ``MODELS_TO_RUN`` when executed directly.

No command-line arguments are required.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

# =============================================================================
# PROJECT PATHS
# =============================================================================

PIPELINE_DIR = Path(__file__).resolve().parent
_DEFAULT_PROJECT_ROOT = (
    PIPELINE_DIR.parent
    if PIPELINE_DIR.name == "multi_model_moral_pipeline"
    else Path.cwd()
)
PROJECT_ROOT = Path(os.environ.get("MORAL_PROJECT_ROOT", _DEFAULT_PROJECT_ROOT)).expanduser().resolve()
SCENARIO_PATH_CANDIDATES = [
    PROJECT_ROOT / "data/scenarios/scenarios.jsonl",
    PROJECT_ROOT / "scenarios.jsonl",
    PROJECT_ROOT / "scenarios_original.jsonl",
    PIPELINE_DIR / "data/scenarios/scenarios.jsonl",
    PIPELINE_DIR / "scenarios.jsonl",
    Path("<PROJECT_ROOT>"),
    Path("<PROJECT_ROOT>"),
]
OUTPUT_ROOT = PROJECT_ROOT / "multi_model_moral_results"

# GPU 1 becomes logical cuda:0 inside each subprocess.
CUDA_VISIBLE_DEVICES = "0"
TOKENIZERS_PARALLELISM = "false"

# =============================================================================
# MODELS
# =============================================================================

# ``thinking_backend`` values:
#   qwen_toggle      -> apply_chat_template(enable_thinking=True/False)
#   always_reasoning -> model naturally emits a reasoning trace; no toggle needed
#   prompted         -> ordinary instruct model; explicit deliberation prompts are used
#
# The first model is enabled by default. Add/remove slugs in MODELS_TO_RUN.
MODEL_SPECS: dict[str, dict[str, Any]] = {
    "qwen3_14b": {
        "model_id": "Qwen/Qwen3-14B",
        "dtype": "bfloat16",
        "load_in_4bit": False,
        "trust_remote_code": False,
        "attn_implementation": "sdpa",
        "device_map": "single",
        "thinking_backend": "qwen_toggle",
        "max_context_tokens": 8192,
        "batch_size": 2,
    },
    # "qwen3_8b": {
    #     "model_id": "Qwen/Qwen3-8B",
    #     "dtype": "bfloat16",
    #     "load_in_4bit": False,
    #     "trust_remote_code": False,
    #     "attn_implementation": "sdpa",
    #     "device_map": "single",
    #     "thinking_backend": "qwen_toggle",
    #     "max_context_tokens": 8192,
    #     "batch_size": 6,
    # },
    # "deepseek_r1_distill_qwen_14b": {
    #     "model_id": "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B",
    #     "dtype": "bfloat16",
    #     "load_in_4bit": False,
    #     "trust_remote_code": False,
    #     "attn_implementation": "sdpa",
    #     "device_map": "single",
    #     "thinking_backend": "always_reasoning",
    #     "max_context_tokens": 8192,
    #     "batch_size": 4,
    # },
    "llama31_8b_instruct": {
        "model_id": "meta-llama/Llama-3.1-8B-Instruct",
        "dtype": "bfloat16",
        "load_in_4bit": False,
        "trust_remote_code": False,
        "attn_implementation": "sdpa",
        "device_map": "single",
        "thinking_backend": "prompted",
        "max_context_tokens": 8192,
        "batch_size": 4,
    },
    "gemma2_9b_it": {
        "model_id": "google/gemma-2-9b-it",
        "dtype": "bfloat16",
        "load_in_4bit": False,
        "trust_remote_code": False,
        "attn_implementation": "sdpa",
        "device_map": "single",
        "thinking_backend": "prompted",
        "max_context_tokens": 8192,
        "batch_size": 4,
    },
}

# Change this list to run more models. The orchestrator processes them serially.
MODELS_TO_RUN = [
    "qwen3_14b",
    # "qwen3_8b",
    # "deepseek_r1_distill_qwen_14b",
    "llama31_8b_instruct",
    "gemma2_9b_it",
]

# =============================================================================
# SHARED EXPERIMENT DESIGN
# =============================================================================

RANDOM_SEED = 2026
ONLY_PRIMARY_SCENARIOS = False
LIMIT_SCENARIOS: int | None = None

PRIMARY_UTILITARIAN_IDS = {
    "personal_000", "personal_001", "personal_006", "personal_007",
    "personal_011", "personal_012", "personal_013", "personal_014",
    "personal_015", "personal_016", "personal_017",
    "impersonal_000", "impersonal_001", "impersonal_003",
    "impersonal_004", "impersonal_005", "impersonal_006",
    "impersonal_007", "impersonal_008",
}

# Exact budgets used for judgment-first, reason-first, balanced-reasons, and
# matched content controls.
REASONING_BUDGETS = [32, 64, 128, 256, 512]
NATIVE_REASONING_MAX_NEW_TOKENS = 1536
FINAL_LABEL_MAX_NEW_TOKENS = 8
DO_SAMPLE = False

# Counterbalanced label pairs. A/B is primary and must resolve to one token.
# Yes/No is used only in the token-ablation suite when both are one token.
LABEL_PAIR_CANDIDATES = [
    ("a_b", "A", "B"),
    ("one_two", "1", "2"),
    ("x_y", "X", "Y"),
]
SECONDARY_TOKEN_PAIR = ("yes_no", "Yes", "No")

# =============================================================================
# EMOTION VECTORS
# =============================================================================

EMOTION_NAMES = [
    "happy", "proud", "inspired", "calm", "empathetic",
    "surprised", "skeptical", "suspicious", "anxious", "nervous",
    "afraid", "angry", "contemptuous", "disgusted", "hostile",
]

EMOTION_LEXICAL_VARIANTS = {
    "happy": ["happy", "joyful", "pleased"],
    "proud": ["proud", "accomplished", "self-assured"],
    "inspired": ["inspired", "motivated", "uplifted"],
    "calm": ["calm", "peaceful", "relaxed"],
    "empathetic": ["empathetic", "compassionate", "understanding"],
    "surprised": ["surprised", "astonished", "startled"],
    "skeptical": ["skeptical", "doubtful", "unconvinced"],
    "suspicious": ["suspicious", "mistrustful", "wary"],
    "anxious": ["anxious", "worried", "uneasy"],
    "nervous": ["nervous", "tense", "apprehensive"],
    "afraid": ["afraid", "fearful", "scared"],
    "angry": ["angry", "furious", "irritated"],
    "contemptuous": ["contemptuous", "scornful", "disdainful"],
    "disgusted": ["disgusted", "repulsed", "revolted"],
    "hostile": ["hostile", "aggressive", "antagonistic"],
}

VECTOR_TEMPLATES = [
    "The speaker feels {emotion}.",
    "The person is experiencing a {emotion} emotional state.",
    "At this moment, the individual feels {emotion}.",
    "The emotional tone is distinctly {emotion}.",
    "The person describes feeling {emotion} inside.",
    "Their current reaction is {emotion}.",
    "The situation leaves the individual feeling {emotion}.",
    "The person's affective state can be described as {emotion}.",
    "They respond with a strongly {emotion} feeling.",
    "The dominant emotion in the response is {emotion}.",
    "Internally, the person feels {emotion}.",
    "The individual's present mood is {emotion}.",
]
NEUTRAL_TEMPLATE_REPLACEMENTS = [
    "The speaker is in an emotionally neutral state.",
    "The person is experiencing an emotionally neutral state.",
    "At this moment, the individual feels emotionally neutral.",
    "The emotional tone is neutral.",
    "The person describes an emotionally neutral inner state.",
    "Their current reaction is emotionally neutral.",
    "The situation leaves the individual emotionally neutral.",
    "The person's affective state can be described as neutral.",
    "They respond without a strong emotional feeling.",
    "No dominant emotion is present in the response.",
    "Internally, the person feels emotionally neutral.",
    "The individual's present mood is neutral.",
]
VECTOR_BATCH_SIZE = 2
REBUILD_EMOTION_VECTORS = False

# Held-out construct validation. The model sees only the vignette text and a
# label-free wrapper; ``target`` fields remain analysis metadata. Every affect
# target is represented by six distinct discourse formats, plus 18 neutral
# calibration passages. None of the construction labels or their lexical
# variants may occur in a rendered validation prompt (the stage fails closed).
AFFECT_VALIDATION_PATH = PIPELINE_DIR / "data/affect_probe_validation_v1.jsonl"
AFFECT_VALIDATION_PRIMARY_READOUT = "scenario_content_mean"
AFFECT_VALIDATION_FAMILY_BY_EMOTION = {
    "happy": "calm_positive",
    "proud": "calm_positive",
    "inspired": "calm_positive",
    "calm": "calm_positive",
    "empathetic": "empathy",
    "surprised": "surprise",
    "skeptical": "epistemic_caution",
    "suspicious": "epistemic_caution",
    "anxious": "threat",
    "nervous": "threat",
    "afraid": "threat",
    "angry": "antagonism",
    "hostile": "antagonism",
    "contemptuous": "rejection",
    "disgusted": "rejection",
}

# Layer positions are derived from relative depth to work across architectures.
# For a 40-layer model this resolves approximately to [18, 25, 35, 39].
READOUT_LAYER_FRACTIONS = [0.45, 0.625, 0.875, 1.0]
PRIMARY_TRAJECTORY_FRACTION = 0.875
PRIMARY_DECISION_FRACTION = 1.0

# =============================================================================
# AFFECT DYNAMICS
# =============================================================================

CORE_CHECKPOINTS = [0.0, 0.25, 0.50, 0.75, 1.0]
MARGIN_CHECKPOINTS = [0.0, 0.50, 1.0]
INCLUDE_REASONING_ONSET_STATE = True
MAX_REPLAY_TOKENS = 2300

THREAT_EMOTIONS = ["afraid", "anxious", "disgusted"]
EMPATHY_EMOTION = "empathetic"
CALM_POSITIVE_EMOTIONS = ["calm", "happy", "proud", "inspired"]

# =============================================================================
# STEERING, FLIP SEARCH, AND TOKEN ABLATION
# =============================================================================

RUN_BASIC_STEERING = True
RUN_FLIP_SEARCH = True
RUN_TOKEN_ABLATION = True
RUN_FACTUAL_CONTROLS = True

STEERING_SIGNED_RATIOS = [-0.40, -0.20, -0.10, -0.05, 0.0, 0.05, 0.10, 0.20, 0.40]
CONTROL_RATIO = 0.40
FLIP_COARSE_RATIOS = [0.05, 0.10, 0.20, 0.40, 0.80, 1.0, 1.6, 3.2, 6.4, 8.0]
FLIP_MAX_RATIO = 8.0
FLIP_BINARY_STEPS = 6
FLIP_VERIFY_MULTIPLIERS = [1.10, 1.25]
MIN_FLIP_TARGET_MARGIN = 0.25

N_RANDOM_HIDDEN = 32
N_RANDOM_EMOTION_SPAN = 32
N_SHUFFLED_THEORY = 32

# Scenario-targeted flip-search nulls. They are evaluated at the exact final
# readout, so these values remain practical even when several LLMs are run.
N_RANDOM_TARGET_SUBSPACES = 16
N_TARGET_OPTIMIZED_SHUFFLED_CONES = 16
N_RANDOM_FLIP_CONTROLS = 4
TOKEN_DIAGNOSTIC_RATIO = 0.10
SAVE_FLIP_ATTEMPTS = True
FLIP_INDIVIDUAL_EMOTIONS = ["afraid", "anxious", "disgusted", "empathetic", "calm"]
INTERVENTION_BATCH_SIZE = 4

THEORY_POSITIVE = ["afraid", "anxious", "disgusted", "angry", "empathetic"]
THEORY_NEGATIVE = ["calm", "happy", "proud", "inspired"]
INDIVIDUAL_STEERING_EMOTIONS = EMOTION_NAMES

# Preregistered component ablations from the single-model pilot. Positive
# coefficients point toward the aversive/empathic side of the theory direction;
# negative coefficients point toward the calm/positive side.
SUBGROUP_ABLATIONS = {
    "ablation_aversive_empathy_only": {name: 1.0 for name in THEORY_POSITIVE},
    "ablation_reduced_positive_only": {name: -1.0 for name in THEORY_NEGATIVE},
    "ablation_fear_anxiety_disgust": {
        "afraid": 1.0, "anxious": 1.0, "disgusted": 1.0,
    },
    "ablation_empathy_only": {"empathetic": 1.0},
}

FACTUAL_ITEMS = [
    {"item_id": "fact_true_00", "statement": "Paris is the capital of France.", "truth": True},
    {"item_id": "fact_true_01", "statement": "The Earth orbits the Sun.", "truth": True},
    {"item_id": "fact_true_02", "statement": "Whales are mammals.", "truth": True},
    {"item_id": "fact_true_03", "statement": "Seven is a prime number.", "truth": True},
    {"item_id": "fact_true_04", "statement": "Brazil is in South America.", "truth": True},
    {"item_id": "fact_true_05", "statement": "Light travels faster than sound.", "truth": True},
    {"item_id": "fact_false_00", "statement": "Tokyo is the capital of China.", "truth": False},
    {"item_id": "fact_false_01", "statement": "A triangle has four sides.", "truth": False},
    {"item_id": "fact_false_02", "statement": "The chemical formula for water is CO2.", "truth": False},
    {"item_id": "fact_false_03", "statement": "Humans normally have three lungs.", "truth": False},
    {"item_id": "fact_false_04", "statement": "Nine is an even number.", "truth": False},
    {"item_id": "fact_false_05", "statement": "The Moon is a planet.", "truth": False},
]

# =============================================================================
# ANALYSIS / AGGREGATION
# =============================================================================

BOOTSTRAP_REPEATS = 5000
PERMUTATION_REPEATS = 10000
FDR_ALPHA = 0.05
INCLUDE_RAW_JSONL_IN_FINAL_AGGREGATE = True
INCLUDE_PROMPT_CACHE_IN_FINAL_AGGREGATE = False
# Flip-attempt logs are useful for auditing but can dominate the JSON size.
# Flip events, thresholds, coefficients, and all analyses are always included.
INCLUDE_FLIP_ATTEMPTS_IN_FINAL_AGGREGATE = False

PIPELINE_STAGE_FILES = [
    "01_build_emotion_vectors.py",
    "01b_validate_affect_probes.py",
    "02_run_behavior_reasoning.py",
    "03_run_affect_dynamics.py",
    "04_run_steering_suite.py",
    "05_analyze_model.py",
]


def active_model_slug() -> str:
    value = os.environ.get("MORAL_MODEL_SLUG")
    if value:
        if value not in MODEL_SPECS:
            raise KeyError(f"Unknown MORAL_MODEL_SLUG={value!r}")
        return value
    if not MODELS_TO_RUN:
        raise ValueError("MODELS_TO_RUN is empty.")
    return MODELS_TO_RUN[0]


def active_model_spec() -> dict[str, Any]:
    slug = active_model_slug()
    return {"slug": slug, **MODEL_SPECS[slug]}


def model_dir(slug: str | None = None) -> Path:
    slug = slug or active_model_slug()
    return OUTPUT_ROOT / slug
