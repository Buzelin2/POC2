"""Locations of the per-model run outputs for the three stimulus tiers.

The analysis scripts read only the aggregated ``analysis/`` and
``affect_validation/`` outputs of each run, never the raw activation dumps.

Expected layout under the runs root::

    runs/
      canonical/<model>/{analysis,affect_validation,emotion_vectors}/
      counterfactual_pairs/<model>/{analysis,...}/
      no_consensus_856/<model>/{analysis,...}/

Set ``MORAL_RUNS_ROOT`` to point elsewhere; it defaults to ``runs/`` next to
the package root.
"""
import os
import pathlib

RUNS = pathlib.Path(os.environ.get(
    "MORAL_RUNS_ROOT", pathlib.Path(__file__).resolve().parents[1] / "runs"))

MODELS = ["qwen3_14b", "llama31_8b_instruct", "gemma2_9b_it"]
PRETTY = {"qwen3_14b": "Qwen3-14B",
          "llama31_8b_instruct": "Llama-3.1-8B",
          "gemma2_9b_it": "Gemma-2-9B"}

TIER_DIR = {"canonical": "canonical",
            "paired": "counterfactual_pairs",
            "stress856": "no_consensus_856"}

TIERS = {tier: {m: str(RUNS / sub / m) for m in MODELS}
         for tier, sub in TIER_DIR.items()}

TIER_LABEL = {"canonical": "Canonical Greene (36)",
              "paired": "Counterfactual pairs (18 pairs)",
              "stress856": "No-consensus stress test (856)"}

STIMULI = pathlib.Path(os.environ.get(
    "MORAL_STIMULI_DIR", pathlib.Path(__file__).resolve().parents[1] / "stimuli"))

TABLES = pathlib.Path(os.environ.get(
    "MORAL_TABLES_DIR", pathlib.Path(__file__).resolve().parents[1] / "tables"))


def table(name):
    """Destination path for a generated table, creating the directory once."""
    TABLES.mkdir(parents=True, exist_ok=True)
    return str(TABLES / name)


def analysis(tier, model, name):
    return os.path.join(TIERS[tier][model], "analysis", name)


def check():
    ok = True
    for t, d in TIERS.items():
        for m, root in d.items():
            a = pathlib.Path(root) / "analysis"
            n = len(list(a.iterdir())) if a.is_dir() else 0
            print(f"{t:10s} {m:22s} analysis={'OK ' if a.is_dir() else 'AUSENTE'} ({n} arquivos)")
            ok &= a.is_dir()
    return ok


if __name__ == "__main__":
    print(f"runs root: {RUNS}\nstimuli:   {STIMULI}\n")
    check()
