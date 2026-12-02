# Hyperparameters

Generated from the run snapshots in this directory. Values are identical
across stimulus tiers unless noted.

## Decoding and model loading

| Model | Checkpoint | dtype | Attention | Max context | Batch | Reasoning interface |
|---|---|---|---|---|---|---|
| qwen3_14b | `Qwen/Qwen3-14B` | bfloat16 | sdpa | 8192 | 2 | qwen_toggle |
| llama31_8b_instruct | `meta-llama/Llama-3.1-8B-Instruct` | bfloat16 | sdpa | 8192 | 4 | prompted |
| gemma2_9b_it | `google/gemma-2-9b-it` | bfloat16 | sdpa | 8192 | 4 | prompted |

Decoding is deterministic (greedy); no sampling parameters are used.
`load_in_4bit` is false and `trust_remote_code` is false for all models.

## Reasoning protocol

- Deliberation budgets: [32, 64, 128, 256, 512] tokens.
- Orders: fast (no deliberation), judgment-first, reason-first, balanced-reasons,
  plus a native-reasoning reference condition.
- Content controls: coherent-self, shuffled-self, irrelevant-same-type,
  pro-CARRY OUT and pro-REFRAIN directional arguments.
- Every decision is scored under both response mappings (normal and swapped).

## Affect directions

- 15 concepts: happy, proud, inspired, calm, empathetic, surprised, skeptical, suspicious, anxious, nervous, afraid, angry, contemptuous, disgusted, hostile.
- 12 matched affective/neutral prompt pairs per concept.
- Readout layer fractions of total depth: [0.45, 0.625, 0.875, 1.0].
- Directions are built per model, frozen, then scored by cosine similarity;
  primary scores are residualised against the response-label axes.

### Resolved layer plans

| Model | Layers | Hidden | Content | Middle | Trajectory | Decision | Late window |
|---|---|---|---|---|---|---|---|
| qwen3_14b | 40 | 5120 | 18 | 24 | 34 | 39 | 34--39 |
| llama31_8b_instruct | 32 | 4096 | 14 | 19 | 27 | 31 | 27--31 |
| gemma2_9b_it | 42 | 3584 | 18 | 26 | 36 | 41 | 35--41 |

## Interventions

- Signed dose ratios: [-0.4, -0.2, -0.1, -0.05, 0.0, 0.05, 0.1, 0.2, 0.4].
- Coarse flip-search ratios: [0.05, 0.1, 0.2, 0.4, 0.8, 1.0, 1.6, 3.2, 6.4, 8.0].
- Sites: assistant-prefill position (primary) and the late-layer window.
- Each intervention is paired with a zero intervention in the same batch.

### Matched null controls

| Control family | Directions sampled |
|---|---|
| random_hidden | 32 |
| random_emotion_span | 32 |
| shuffled_theory | 32 |
| target_optimized_random_subspace | 16 |
| target_optimized_shuffled_cone | 16 |

## Resampling

10,000 resamples for bootstrap CIs, permutation and sign-flip tests;
seed 20260824 (`analysis/statlib.py`). Benjamini--Hochberg controls the FDR
across affect features, layers and readouts.

## Source integrity

Each snapshot carries a `source_sha256` map with the hash of every pipeline
file as executed, so the shipped code can be checked against the code that
produced the results.
