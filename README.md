# Supplementary code — *Inside Machine Moral Judgment: Auditing Affective Signatures in LLM Moral Decisions*

This package reproduces every number, table and figure reported in the paper and
its technical supplement. It contains the full multi-model pipeline, the
stimulus sets, the exact run configurations, and the analysis scripts that
generate the appendix tables.

Anonymous submission — the package carries no author, institution or host
identifiers, and all filesystem paths are relative or environment-driven.

## 1. Layout

```
pipeline/     eight-stage experimental pipeline (model execution; needs GPUs)
analysis/     table generation from saved run outputs (CPU only, seconds)
stimuli/      the three stimulus tiers plus the affect-probe validation bank
configs/      one configuration snapshot per model x tier, and the layer plans
runs/         aggregated outputs the tables are built from (no GPU needed)
```

## 2. Two ways to reproduce

**(a) Tables from saved outputs — minutes, CPU only.** This is the path we
recommend for verification. It re-derives every appendix table from the
per-model `analysis/` outputs, without loading any model.

```bash
pip install -r pipeline/requirements.txt
cd analysis
python paths.py                              # verifies all 9 model x tier cells
python build_behavior.py                     # Tables A4, A10
python build_reasoning.py                    # Tables A5, A6, A11
python build_affect_steering.py              # Tables A7, A12
python build_steering_full.py                # Tables A8, A9
python build_856.py                          # Table A13
python build_probe_validation.py             # Tables A1, A2, A3
```

Each script writes its LaTeX table into `tables/` and also prints every value to
stdout, so the numbers can be checked without compiling LaTeX.

**(b) Full pipeline from the model weights — days, multi-GPU.** Re-runs the
experiments end to end. Set `MODELS_TO_RUN` and `PROJECT_ROOT` in
`pipeline/moral_pipeline_config.py`, place the tier's `scenarios.jsonl` under
`<PROJECT_ROOT>/data/scenarios/`, then:

```bash
python pipeline/00_run_all_models.py
```

or one stage at a time:

```bash
python pipeline/01_build_emotion_vectors.py    # 15 affect directions per model
python pipeline/01b_validate_affect_probes.py  # held-out probe validation
python pipeline/02_run_behavior_reasoning.py   # fast, native, reasoning orders, content controls
python pipeline/03_run_affect_dynamics.py      # affect and preference trajectories
python pipeline/04_run_steering_suite.py       # steering, nulls, flips, token ablation
python pipeline/05_analyze_model.py            # per-model analysis tables
python pipeline/06_aggregate_models.py         # cross-model aggregate
```

All expensive stages append to JSONL and skip completed keys on a rerun, so an
interrupted run resumes where it stopped. For a smoke test set
`LIMIT_SCENARIOS = 2`, `REASONING_BUDGETS = [32, 64]` and the random-control
counts to 2 in the config, and use a fresh output directory.

## 3. Stimulus tiers

| File | Items | Role |
|---|---|---|
| `stimuli/canonical_36.jsonl` | 36 (18 personal / 18 impersonal) | primary benchmark |
| `stimuli/counterfactual_pairs_36.jsonl` | 36 (18 pairs) | construct-validity check |
| `stimuli/no_consensus_856.jsonl` | 856 (20 personal / 836 impersonal) | stress test |
| `stimuli/affect_probe_validation_v1.jsonl` | 90 vignettes + 18 neutral | held-out probe validation |

The plain-text sources of the canonical and counterfactual items are also
included: `personal.txt`, `impersonal.txt`, `personal_turns_impersonal.txt`
(the analysed rewrites) and `impersonal_turns_personal.txt` (authored but not
analysed, see supplement A.3).

`analysis/pair_diagnostics.py` reports structural diagnostics of the rewrite
manipulation. It is not used by any table in the paper and is included for
completeness.

## 4. Run-output layout

`runs/` already contains everything the analysis scripts read, so section 2(a)
works with no configuration. `MORAL_RUNS_ROOT` repoints it at the outputs of
your own full pipeline run. The expected layout is one directory per model
under each tier:

```
runs/
  canonical/<model>/{analysis,affect_validation,emotion_vectors}/
  counterfactual_pairs/<model>/analysis/
  no_consensus_856/<model>/analysis/
```

with `<model>` in `qwen3_14b`, `llama31_8b_instruct`, `gemma2_9b_it`. Only the
aggregated CSV/JSON outputs are read, and only the subset the tables actually
need is shipped. The raw activation dumps (`state_scores.jsonl`,
`dose_response.jsonl`, `flip_attempts.jsonl`, the deliberation and
content-control transcripts) run to several GB per tier, are never needed to
reproduce a table, and are therefore excluded.

## 5. Configurations and hyperparameters

`configs/` holds the snapshot written by each run, one file per model and tier,
plus `layer_plans.json`. `configs/hyperparameters.md` summarises them. Every
value used by the paper is in those files: decoding settings, reasoning budgets,
emotion vocabulary, readout-layer fractions, intervention ratio grids,
random-control counts and source-file hashes.

## 6. Statistical procedures

Implemented in `analysis/statlib.py`, matching the supplement:

- bootstrap CIs over items, 10,000 resamples;
- two-sided permutation tests for independent personal--impersonal contrasts;
- two-sided sign-flip tests for paired within-item contrasts;
- permutation-based Spearman correlations for affect--decision coupling;
- Benjamini--Hochberg FDR across affect features, layers and readouts.

The resampling seed is fixed at `SEED = 20260824`; rerunning reproduces the
reported intervals exactly.

## 7. Which script makes which table

| Table | Script |
|---|---|
| A1--A3 probe validation | `build_probe_validation.py` |
| A4 fast margins, all tiers | `build_behavior.py` |
| A5 reasoning order, canonical | `build_reasoning.py` |
| A6 content controls | `build_reasoning.py` |
| A7 affective composites | `build_affect_steering.py` |
| A8 matched null matrix | `build_steering_full.py` |
| A9 semantic/token decomposition | `build_steering_full.py` |
| A10 paired rewrite contrast | `build_behavior.py` |
| A11 reasoning order, paired tier | `build_reasoning.py` |
| A12 mechanistic summary | `build_affect_steering.py` |
| A13 stress test by source | `build_856.py` |

## 8. Environment

Python 3.12, PyTorch with CUDA, and the Hugging Face stack; see
`pipeline/requirements.txt`. The analysis scripts need only `numpy` (plus
`torch` for the cross-hardware vector comparison in supplement E.2).

Models are loaded in `bfloat16` without quantisation, with `sdpa` attention and
a single-device map. The 14B model needs roughly 30 GB of GPU memory; the 8B and
9B models around 20 GB. Some checkpoints are gated on Hugging Face and require
an accepted licence and a logged-in token.

## 9. Licensing

Model checkpoints and the source datasets of the no-consensus tier remain under
their original licences. On acceptance we will release the code, the processed
non-restricted data and reproduction instructions publicly, subject to those
restrictions.
