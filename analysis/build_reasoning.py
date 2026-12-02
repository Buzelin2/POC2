"""Reasoning-order, budget and content-control tables."""
import csv
import numpy as np
from paths import MODELS, PRETTY, analysis, table
import statlib as S

ORDERS = ["judgment_first", "reason_first", "balanced_reasons", "native_reasoning"]
ORDER_LABEL = {"judgment_first": "Judgment-first", "reason_first": "Reason-first",
               "balanced_reasons": "Balanced-reasons", "native_reasoning": "Native reasoning"}


def read(tier, model, name):
    with open(analysis(tier, model, name)) as fh:
        return list(csv.DictReader(fh))


def condition_effects(tier, model):
    return {(r["condition"], r["scenario_type"]): r
            for r in read(tier, model, "condition_effects.csv")}


def budget_deltas(tier, model, condition):
    """Mean within-item change from the fast judgment, per budget and type."""
    rows = read(tier, model, f"change_{condition}.csv")
    out = {}
    for r in rows:
        key = (int(r["budget"]), r["scenario_type"])
        out.setdefault(key, []).append(float(r["delta_margin"]))
    return {k: (np.mean(v), len(v)) for k, v in out.items()}


def content_contrasts(tier, model):
    """Pool the item-level content controls over budgets."""
    rows = read(tier, model, "content_contrasts.csv")
    cols = ["argument_direction_effect", "coherent_minus_shuffled", "coherent_minus_irrelevant"]
    out = {}
    for c in cols:
        vals = [float(r[c]) for r in rows if r[c] not in ("", "nan")]
        mean, lo, hi = S.boot_ci(vals)
        out[c] = dict(mean=mean, lo=lo, hi=hi, p=S.signflip_p(vals), n=len(vals))
    return out


def tex_condition_effects(tier, out):
    lines = [r"\begin{tabular}{llrrrr}", r"\toprule",
             r"Condition & Model & \multicolumn{2}{c}{Personal} & \multicolumn{2}{c}{Impersonal}\\",
             r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
             r" &  & $\Delta$ margin & $p_{\mathrm{flip}}$ & $\Delta$ margin & $p_{\mathrm{flip}}$\\",
             r"\midrule"]
    for cond in ORDERS:
        for j, m in enumerate(MODELS):
            ce = condition_effects(tier, m)
            cells = []
            for t in ["personal", "impersonal"]:
                r = ce.get((cond, t))
                cells += ([f"{float(r['delta_mean']):+.2f}", S.fmt_p(float(r['delta_signflip_p']))]
                          if r else ["--", "--"])
            first = ORDER_LABEL[cond] if j == 0 else ""
            lines.append(f"{first} & {PRETTY[m]} & " + " & ".join(cells) + r"\\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    open(out, "w").write("\n".join(lines))


def tex_content(out):
    lines = [r"\begin{tabular}{llrr}", r"\toprule",
             r"Contrast & Model & Canonical & Paired rewrites\\",
             r"\midrule"]
    names = {"argument_direction_effect": "Pro-CARRY $-$ pro-REFRAIN",
             "coherent_minus_shuffled": "Coherent $-$ shuffled",
             "coherent_minus_irrelevant": "Coherent $-$ irrelevant"}
    for c, label in names.items():
        for j, m in enumerate(MODELS):
            a = content_contrasts("canonical", m)[c]
            b = content_contrasts("paired", m)[c]
            first = label if j == 0 else ""
            lines.append(f"{first} & {PRETTY[m]} & {a['mean']:+.2f} [{a['lo']:+.2f}, {a['hi']:+.2f}] & "
                         f"{b['mean']:+.2f} [{b['lo']:+.2f}, {b['hi']:+.2f}]\\\\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    open(out, "w").write("\n".join(lines))


if __name__ == "__main__":
    for tier in ["canonical", "paired"]:
        print("=" * 25, tier)
        for cond in ORDERS:
            for m in MODELS:
                ce = condition_effects(tier, m)
                s = []
                for t in ["personal", "impersonal"]:
                    r = ce.get((cond, t))
                    if r:
                        s.append(f"{t[:4]}: d={float(r['delta_mean']):+6.2f} "
                                 f"p={float(r['delta_signflip_p']):.3f} "
                                 f"reinf={float(r['reinforcement_mean']):+6.2f}")
                print(f"  {cond:18s} {PRETTY[m]:14s} " + " | ".join(s))
        print("  -- content controls --")
        for m in MODELS:
            cc = content_contrasts(tier, m)
            print(f"  {PRETTY[m]:14s} dir={cc['argument_direction_effect']['mean']:+7.2f} "
                  f"coh-shuf={cc['coherent_minus_shuffled']['mean']:+6.2f} "
                  f"coh-irr={cc['coherent_minus_irrelevant']['mean']:+6.2f}")
    tex_condition_effects("canonical", table("tab_reasoning_canonical.tex"))
    tex_condition_effects("paired", table("tab_reasoning_paired.tex"))
    tex_content(table("tab_content_controls.tex"))
    print("\ntabelas escritas")
