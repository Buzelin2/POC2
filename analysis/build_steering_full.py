"""Full intervention tables: null-control matrix, semantic/token decomposition,
gradient positive controls and paired-zero audit."""
import csv, json
import numpy as np
from paths import MODELS, PRETTY, TIERS, analysis, table

FAMILIES = ["random_hidden", "random_emotion_span", "shuffled_theory"]
FAM_LABEL = {"random_hidden": "Random hidden", "random_emotion_span": "Random emotion-span",
             "shuffled_theory": "Shuffled theory"}
STRATEGIES = ["last_prefill", "late_prefill"]
STRAT_LABEL = {"last_prefill": "Assistant-prefill", "late_prefill": "Late-layer window"}
PRIMARY = "fixed_theory"


def read(tier, model, name):
    with open(analysis(tier, model, name)) as fh:
        return list(csv.DictReader(fh))


def null_matrix(tier, model):
    out = {}
    for r in read(tier, model, "steering_null_tests.csv"):
        out[(r["strategy"], r["null_family"])] = dict(
            obs=float(r["observed_fixed_odd_component"]),
            null_mean=float(r["null_mean"]), null_sd=float(r["null_sd"]),
            p1=float(r["empirical_p_preregistered_one_sided"]),
            p2=float(r["empirical_p_two_sided"]), n=int(r["null_count"]))
    return out


def decomposition(tier, model):
    """Semantic vs literal-token component of the primary fixed affect direction,
    split by moral items and factual controls."""
    rows = [r for r in read(tier, model, "token_components.csv")
            if r["candidate_family"] == PRIMARY and r["strategy"] == "last_prefill"]
    out = {}
    for dom in ["moral", "factual"]:
        sel = [r for r in rows if r["task_domain"] == dom]
        if not sel:
            continue
        sem = np.array([float(r["semantic_component"]) for r in sel])
        tok = np.array([float(r["token_component"]) for r in sel])
        out[dom] = dict(sem=sem.mean(), sem_sd=sem.std(ddof=1), tok=tok.mean(),
                        tok_sd=tok.std(ddof=1), n=len(sel))
    return out


def zero_audit(tier, model):
    with open(analysis(tier, model, "steering_paired_zero_audit.json")) as fh:
        return json.load(fh)


def tex_nulls(out):
    lines = [r"\begin{tabular}{lllrrrrr}", r"\toprule",
             r"Tier & Site & Null family & Observed & Null mean & Null SD & $p_{\mathrm{1s}}$ & $p_{\mathrm{2s}}$\\"]
    for tier in ["canonical", "paired"]:
        label = {"canonical": "Canonical", "paired": "Pairs"}[tier]
        for m in MODELS:
            lines.append(r"\midrule")
            lines.append(rf"\multicolumn{{8}}{{l}}{{\emph{{{PRETTY[m]} --- {label}}}}}\\")
            nm = null_matrix(tier, m)
            for st in STRATEGIES:
                for f in FAMILIES:
                    d = nm.get((st, f))
                    if not d:
                        continue
                    lines.append(f" & {STRAT_LABEL[st]} & {FAM_LABEL[f]} & {d['obs']:+.4f} & "
                                 f"{d['null_mean']:+.4f} & {d['null_sd']:.4f} & "
                                 f"{d['p1']:.3f} & {d['p2']:.3f}\\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(out, "w").write("\n".join(lines))


def tex_decomposition(out):
    lines = [r"\begin{tabular}{llrrrr}", r"\toprule",
             r"Tier & Model & \multicolumn{2}{c}{Moral items} & \multicolumn{2}{c}{Factual controls}\\",
             r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
             r" &  & Semantic & Token & Semantic & Token\\", r"\midrule"]
    for tier in ["canonical", "paired"]:
        label = {"canonical": "Canonical", "paired": "Pairs"}[tier]
        for j, m in enumerate(MODELS):
            d = decomposition(tier, m)
            mo, fa = d.get("moral"), d.get("factual")
            cells = [f"{mo['sem']:+.3f}" if mo else "--", f"{mo['tok']:+.3f}" if mo else "--",
                     f"{fa['sem']:+.3f}" if fa else "--", f"{fa['tok']:+.3f}" if fa else "--"]
            lines.append(f"{label if j == 0 else ''} & {PRETTY[m]} & " + " & ".join(cells) + r"\\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    open(out, "w").write("\n".join(lines))


if __name__ == "__main__":
    print("== matriz de nulos (p preregistrado unilateral / bilateral) ==")
    for tier in ["canonical", "paired"]:
        for m in MODELS:
            nm = null_matrix(tier, m)
            for st in STRATEGIES:
                cells = " ".join(f"{f.split('_')[-1]}={nm[(st,f)]['p1']:.3f}/{nm[(st,f)]['p2']:.3f}"
                                 for f in FAMILIES if (st, f) in nm)
                print(f"  {tier:10s} {PRETTY[m]:14s} {st:13s} {cells}")
    print("\n== menor p unilateral em qualquer celula ==")
    for tier in ["canonical", "paired"]:
        for m in MODELS:
            nm = null_matrix(tier, m)
            print(f"  {tier:10s} {PRETTY[m]:14s} min p1 = {min(v['p1'] for v in nm.values()):.3f}")
    print("\n== decomposicao semantico/token (direcao fixa, assistant-prefill) ==")
    for tier in ["canonical", "paired"]:
        for m in MODELS:
            d = decomposition(tier, m)
            s = " | ".join(f"{k}: sem={v['sem']:+.3f} tok={v['tok']:+.3f} n={v['n']}"
                           for k, v in d.items())
            print(f"  {tier:10s} {PRETTY[m]:14s} {s}")
    print("\n== auditoria de intervencao zero pareada ==")
    for tier in ["canonical", "paired"]:
        for m in MODELS:
            a = zero_audit(tier, m)
            print(f"  {tier:10s} {PRETTY[m]:14s} mean_err={a['mean_error']:+.5f} "
                  f"mean_abs={a['mean_absolute_error']:.5f} max_abs={a['max_absolute_error']:.3f} n={a['n']}")
    tex_nulls(table("tab_steering_nulls.tex"))
    tex_decomposition(table("tab_steering_decomposition.tex"))
    print("\ntabelas escritas")
