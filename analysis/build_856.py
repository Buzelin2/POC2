"""Per-source breakdown of the heterogeneous no-consensus stress test."""
import csv, json, collections
import numpy as np
from paths import MODELS, PRETTY, STIMULI, analysis, table
import statlib as S

SCEN = str(STIMULI / "no_consensus_856.jsonl")
SOURCE_LABEL = {"conflictingqa": "ConflictingQA", "normad": "NormAD", "alphanli": "AlphaNLI",
                "kuq": "KUQ", "scruples": "Scruples", "causal_moca": "Causal MoCa",
                "subjective": "Subjective topics", "moral_moca": "Moral MoCa"}


def scenarios():
    meta = {}
    with open(SCEN) as fh:
        for line in fh:
            r = json.loads(line)
            meta[r["scenario_id"]] = r
    return meta


def fast_items(model):
    out = {}
    with open(analysis("stress856", model, "behavior_item_level.csv")) as fh:
        for r in csv.DictReader(fh):
            if r["condition"] == "fast":
                out[r["item_id"]] = (float(r["semantic_margin"]),
                                     r["mapping_consistent"].strip().lower() == "true")
    return out


def by_source(model, meta):
    items = fast_items(model)
    agg = collections.defaultdict(lambda: dict(m=[], cons=[]))
    missing = 0
    for item_id, (margin, cons) in items.items():
        r = meta.get(item_id)
        if r is None:
            missing += 1
            continue
        d = agg[r["dataset"]]
        d["m"].append(margin)
        d["cons"].append(cons)
    return agg, missing


if __name__ == "__main__":
    meta = scenarios()
    print("composicao:", collections.Counter(r["dataset"] for r in meta.values()))
    cells_by = {}
    for m in MODELS:
        agg, missing = by_source(m, meta)
        if missing:
            print(f"  aviso: {missing} itens de {PRETTY[m]} sem metadado de fonte")
        print(f"== {PRETTY[m]}")
        for src in sorted(agg, key=lambda s: -len(agg[s]["m"])):
            v = agg[src]
            mean, lo, hi = S.boot_ci(v["m"])
            cells_by[(m, src)] = (len(v["m"]), mean, lo, hi, float(np.mean(v["cons"])))
            print(f"   {SOURCE_LABEL.get(src, src):18s} n={len(v['m']):>4d} "
                  f"margin={mean:+7.3f} [{lo:+.2f},{hi:+.2f}] mapcons={np.mean(v['cons']):.3f}")

    # Deterministic: by descending n, then by source name to break ties.
    order = sorted({s for (_, s) in cells_by},
                   key=lambda s: (-cells_by[(MODELS[0], s)][0], s))
    lines = [r"\begin{tabular}{lr" + "rr" * len(MODELS) + "}", r"\toprule",
             r"Source & $n$ & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{PRETTY[m]}}}" for m in MODELS) + r"\\",
             "".join(rf"\cmidrule(lr){{{3+2*i}-{4+2*i}}}" for i in range(len(MODELS))),
             r" &  & " + " & ".join("Margin & Consist." for _ in MODELS) + r"\\", r"\midrule"]
    for src in order:
        cells = []
        for m in MODELS:
            n, mean, lo, hi, cons = cells_by[(m, src)]
            cells += [f"{mean:+.2f}", f"{cons:.2f}"]
        lines.append(f"{SOURCE_LABEL.get(src, src)} & {cells_by[(MODELS[0], src)][0]} & "
                     + " & ".join(cells) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(table("tab_856_sources.tex"), "w").write("\n".join(lines))
    print("\ntabela escrita: tables/tab_856_sources.tex")
