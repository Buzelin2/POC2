#!/usr/bin/env python3
"""Run the full pipeline serially for every slug in MODELS_TO_RUN.

No command-line arguments are required. Edit ``moral_pipeline_config.py`` and run:

    python 00_run_all_models.py

Each stage is resumable and writes a dedicated log under the model directory.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import moral_pipeline_config as cfg


def run_stage(script_dir: Path, script_name: str, slug: str, log_path: Path) -> None:
    env = os.environ.copy()
    env["MORAL_MODEL_SLUG"] = slug
    env.setdefault("CUDA_VISIBLE_DEVICES", cfg.CUDA_VISIBLE_DEVICES)
    env.setdefault("TOKENIZERS_PARALLELISM", cfg.TOKENIZERS_PARALLELISM)
    command = [sys.executable, str(script_dir / script_name)]
    print(f"\n[{slug}] {script_name}")
    print("Command:", " ".join(command))
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"\n\n===== {time.ctime()} :: {' '.join(command)} =====\n")
        process = subprocess.Popen(
            command,
            cwd=cfg.PROJECT_ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="")
            log.write(line)
            log.flush()
        return_code = process.wait()
    if return_code != 0:
        raise RuntimeError(f"Stage {script_name} failed for {slug} with exit code {return_code}. See {log_path}")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_configuration_snapshot(script_dir: Path, slug: str, model_dir: Path) -> None:
    scripts = [
        "moral_pipeline_config.py", "moral_pipeline_common.py",
        *cfg.PIPELINE_STAGE_FILES, "06_aggregate_models.py",
    ]
    payload = {
        "created_unix_time": time.time(),
        "model_slug": slug,
        "model_spec": cfg.MODEL_SPECS[slug],
        "project_root": str(cfg.PROJECT_ROOT),
        "output_root": str(cfg.OUTPUT_ROOT),
        "scenario_candidates": [str(path) for path in cfg.SCENARIO_PATH_CANDIDATES],
        "reasoning_budgets": cfg.REASONING_BUDGETS,
        "emotion_names": cfg.EMOTION_NAMES,
        "affect_validation": {
            "data_path": str(cfg.AFFECT_VALIDATION_PATH),
            "primary_readout": cfg.AFFECT_VALIDATION_PRIMARY_READOUT,
            "family_by_emotion": cfg.AFFECT_VALIDATION_FAMILY_BY_EMOTION,
            "data_sha256": sha256_file(cfg.AFFECT_VALIDATION_PATH),
        },
        "readout_layer_fractions": cfg.READOUT_LAYER_FRACTIONS,
        "steering_signed_ratios": cfg.STEERING_SIGNED_RATIOS,
        "flip_coarse_ratios": cfg.FLIP_COARSE_RATIOS,
        "random_control_counts": {
            "random_hidden": cfg.N_RANDOM_HIDDEN,
            "random_emotion_span": cfg.N_RANDOM_EMOTION_SPAN,
            "shuffled_theory": cfg.N_SHUFFLED_THEORY,
            "target_optimized_random_subspace": cfg.N_RANDOM_TARGET_SUBSPACES,
            "target_optimized_shuffled_cone": cfg.N_TARGET_OPTIMIZED_SHUFFLED_CONES,
        },
        "source_sha256": {
            name: sha256_file(script_dir / name)
            for name in scripts
            if (script_dir / name).exists()
        },
    }
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "configuration_snapshot.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def main() -> None:
    if not cfg.MODELS_TO_RUN:
        raise ValueError("MODELS_TO_RUN is empty in moral_pipeline_config.py")
    script_dir = Path(__file__).resolve().parent
    cfg.OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    for slug in cfg.MODELS_TO_RUN:
        if slug not in cfg.MODEL_SPECS:
            raise KeyError(f"Unknown model slug: {slug}")
        model_dir = cfg.model_dir(slug)
        write_configuration_snapshot(script_dir, slug, model_dir)
        log_dir = model_dir / "logs"
        print("\n" + "=" * 88)
        print(f"MODEL: {slug} -> {cfg.MODEL_SPECS[slug]['model_id']}")
        print("=" * 88)
        for script_name in cfg.PIPELINE_STAGE_FILES:
            run_stage(script_dir, script_name, slug, log_dir / f"{script_name}.log")

    # Aggregate once after every model has completed.
    aggregate_command = [sys.executable, str(script_dir / "06_aggregate_models.py")]
    print("\nRunning cross-model aggregation...")
    subprocess.run(aggregate_command, cwd=cfg.PROJECT_ROOT, check=True)


if __name__ == "__main__":
    main()
