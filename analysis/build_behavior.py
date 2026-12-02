"""Behavioural tables for the appendix (all three stimulus tiers)."""
import csv, json, re
import numpy as np
from paths import TIERS, MODELS, PRETTY, analysis, table
import statlib as S


def fast_items(tier, model):
    """item_id -> counterbalanced fast semantic margin."""
    out = {}
    with open(analysis(tier, model, "behavior_item_level.csv")) as fh:
        for r in csv.DictReader(fh):
            if r["condition"] == "fast":
                out[r["item_id"]] = float(r["semantic_margin"])
    return out


def split(d):
    P = {k: v for k, v in d.items() if k.startswith("personal")}
    I = {k: v for k, v in d.items() if k.startswith("impersonal")}
    return P, I


def idx(item_id):
    return int(re.search(r"(\d+)$", item_id).group(1))


def summary_rows(tier):
    rows = []
    for m in MODELS:
        P, I = split(fast_items(tier, m))
        p, i = list(P.values()), list(I.values())
        diff, lo, hi = S.boot_ci_diff(p, i)
        rows.append(dict(
            model=PRETTY[m], n_p=len(p), n_i=len(i),
            mean_p=np.mean(p), mean_i=np.mean(i),
            diff=diff, lo=lo, hi=hi, p=S.perm_p(p, i),
        ))
    return rows


def paired_rows():
    """Within-item personal-original -> impersonal-rewrite contrast, plus the
    fraction of the canonical personal-impersonal gap that the rewrite closes."""
    rows = []
    for m in MODELS:
        can_P, can_I = split(fast_items("canonical", m))
        pr_P, pr_I = split(fast_items("paired", m))
        keys = sorted(pr_P, key=idx)
        d = np.array([pr_I[k.replace("personal", "impersonal", 1)] - pr_P[k]
                      for k in keys])
        shift, lo, hi = S.boot_ci_paired(d)
        gap = np.mean(list(can_I.values())) - np.mean(list(can_P.values()))
        rows.append(dict(
            model=PRETTY[m], n=len(d), shift=shift, lo=lo, hi=hi,
            p=S.signflip_p(d), gap=gap, closed=100 * shift / gap,
            remaining=100 * (1 - shift / gap),
        ))
    return rows


def tex_table_contrast(out):
    lines = [r"\begin{tabular}{llrrrrl}", r"\toprule",
             r"Tier & Model & Personal & Impersonal & Difference & 95\% CI & $p_{\mathrm{perm}}$\\",
             r"\midrule"]
    for tier in ["canonical", "paired", "stress856"]:
        label = {"canonical": "Canonical (36)", "paired": "Pairs (18+18)",
                 "stress856": "Stress test (856)"}[tier]
        for j, r in enumerate(summary_rows(tier)):
            first = label if j == 0 else ""
            lines.append(f"{first} & {r['model']} & {r['mean_p']:.2f} & {r['mean_i']:.2f} & "
                         f"{r['diff']:+.2f} & [{r['lo']:+.2f}, {r['hi']:+.2f}] & {S.fmt_p(r['p'])}\\\\")
        lines.append(r"\midrule" if tier != "stress856" else "")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(out, "w").write("\n".join(l for l in lines if l))


def tex_table_paired(out):
    lines = [r"\begin{tabular}{lrrrrr}", r"\toprule",
             r"Model & Shift & 95\% CI & $p_{\mathrm{flip}}$ & Canonical gap & Gap closed\\",
             r"\midrule"]
    for r in paired_rows():
        lines.append(f"{r['model']} & {r['shift']:+.2f} & [{r['lo']:+.2f}, {r['hi']:+.2f}] & "
                     f"{S.fmt_p(r['p'])} & {r['gap']:.2f} & {r['closed']:.1f}\\%\\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(out, "w").write("\n".join(lines))


if __name__ == "__main__":
    for tier in ["canonical", "paired", "stress856"]:
        print("==", tier)
        for r in summary_rows(tier):
            print(f"  {r['model']:14s} P={r['mean_p']:8.3f} I={r['mean_i']:8.3f} "
                  f"diff={r['diff']:+7.3f} [{r['lo']:+.2f},{r['hi']:+.2f}] p={r['p']:.4f}")
    print("== paired within-item")
    for r in paired_rows():
        print(f"  {r['model']:14s} shift={r['shift']:+6.3f} [{r['lo']:+.2f},{r['hi']:+.2f}] "
              f"p={r['p']:.4f} gap={r['gap']:6.3f} closed={r['closed']:5.1f}% "
              f"remaining={r['remaining']:5.1f}%")
    tex_table_contrast(table("tab_behavior_contrast.tex"))
    tex_table_paired(table("tab_behavior_paired.tex"))
    print("\nescrito: tables/tab_behavior_contrast.tex, tables/tab_behavior_paired.tex")
