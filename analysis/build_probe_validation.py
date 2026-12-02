"""Held-out affect-probe validation tables (A.8), rebuilt from the run outputs
so that the supplement is self-contained."""
import csv, json
from paths import MODELS, PRETTY, TIERS, table

FAMILY_OF_PROBE = None  # fine-grained probes are read directly from per_probe_metrics


def vroot(model):
    return TIERS["canonical"][model] + "/affect_validation"


def read(model, name):
    with open(f"{vroot(model)}/{name}") as fh:
        return list(csv.DictReader(fh))


def primary(model, granularity):
    for r in read(model, "metrics.csv"):
        if r["is_primary"] == "True" and r["granularity"] == granularity:
            return r
    raise KeyError((model, granularity))


def probes(model):
    """Fine-grained probe rows under the primary specification."""
    p = primary(model, "fine")
    return [r for r in read(model, "per_probe_metrics.csv")
            if r["granularity"] == "fine" and r["readout"] == p["readout"]
            and r["layer"] == p["layer"] and r["vector_mode"] == p["vector_mode"]
            and r["calibration"] == p["calibration"]]


def supported(row, alpha=0.05):
    return (float(row["one_vs_rest_auc"]) > 0.5 and float(row["target_vs_neutral_auc"]) > 0.5
            and float(row["one_vs_rest_q"]) <= alpha and float(row["target_vs_neutral_q"]) <= alpha)


def tex_primary(out):
    lines = [r"\begin{tabular}{lrlrrrlrr}", r"\toprule",
             r"Model & Fine top-1 & 95\% CI & Fine top-3 & Fine MRR & Family top-1 & 95\% CI & Family MRR & Supported\\",
             r"\midrule"]
    for m in MODELS:
        f, fa = primary(m, "fine"), primary(m, "family")
        n_sup = sum(supported(r) for r in probes(m))
        lines.append(
            f"{PRETTY[m]} & {float(f['macro_top1_accuracy']):.3f} & "
            f"[{float(f['macro_top1_ci_low']):.3f}, {float(f['macro_top1_ci_high']):.3f}] & "
            f"{float(f['top3_accuracy']):.3f} & {float(f['mean_reciprocal_rank']):.3f} & "
            f"{float(fa['macro_top1_accuracy']):.3f} & "
            f"[{float(fa['macro_top1_ci_low']):.3f}, {float(fa['macro_top1_ci_high']):.3f}] & "
            f"{float(fa['mean_reciprocal_rank']):.3f} & {n_sup}/15\\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(out, "w").write("\n".join(lines))


def tex_probe_level(out):
    lines = [r"\begin{tabular}{lp{4.6cm}p{2.4cm}l}", r"\toprule",
             r"Model & Individually supported directions & Unsupported directions & Unsupported family\\",
             r"\midrule"]
    for m in MODELS:
        rows = probes(m)
        sup = sorted(r["probe"] for r in rows if supported(r))
        uns = sorted(r["probe"] for r in rows if not supported(r))
        lines.append(f"{PRETTY[m]} & {', '.join(sup)} & {', '.join(uns)} & epistemic caution\\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(out, "w").write("\n".join(lines))


def tex_format(out):
    lines = [r"\begin{tabular}{llrrrr}", r"\toprule",
             r"Model & Format & Fine top-1 & Fine top-3 & Family micro top-1 & Family macro top-1\\"]
    for m in MODELS:
        lines.append(r"\midrule")
        rows = read(m, "format_metrics.csv")
        fmts = [r["format"] for r in rows if r["granularity"] == "fine"]
        for j, fmt in enumerate(fmts):
            fine = next(r for r in rows if r["format"] == fmt and r["granularity"] == "fine")
            fam = next(r for r in rows if r["format"] == fmt and r["granularity"] == "family")
            lines.append(f"{PRETTY[m] if j == 0 else ''} & {fmt.replace('_', '-').capitalize()} & "
                         f"{float(fine['top1_accuracy']):.3f} & {float(fine['top3_accuracy']):.3f} & "
                         f"{float(fam['top1_accuracy']):.3f} & {float(fam['macro_top1_accuracy']):.3f}\\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(out, "w").write("\n".join(lines))


if __name__ == "__main__":
    for m in MODELS:
        f, fa = primary(m, "fine"), primary(m, "family")
        rows = probes(m)
        print(f"{PRETTY[m]:14s} fine={float(f['macro_top1_accuracy']):.3f} "
              f"family={float(fa['macro_top1_accuracy']):.3f} "
              f"supported={sum(supported(r) for r in rows)}/15 "
              f"nao suportadas={sorted(r['probe'] for r in rows if not supported(r))}")
    tex_primary(table("tab_probe_primary.tex"))
    tex_probe_level(table("tab_probe_level.tex"))
    tex_format(table("tab_probe_format.tex"))
    print("\ntabelas escritas")
