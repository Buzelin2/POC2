"""Affect-representation, affect-dynamics and steering tables."""
import csv
import numpy as np
from paths import MODELS, PRETTY, analysis, table
import statlib as S

# Primary intervention site declared in the methods: the assistant-prefill position.
STRATEGY = "last_prefill"

COMPOSITES = ["residual_composite__threat_affect",
              "residual_composite__empathy",
              "residual_composite__calm_positive",
              "residual_composite__affective_orientation",
              "residual_composite__emotion_span_fraction"]
COMP_LABEL = {"residual_composite__threat_affect": "Threat",
              "residual_composite__empathy": "Empathy",
              "residual_composite__calm_positive": "Calm-positive",
              "residual_composite__affective_orientation": "Affect orientation",
              "residual_composite__emotion_span_fraction": "Emotion-span fraction"}


def read(tier, model, name):
    with open(analysis(tier, model, name)) as fh:
        return list(csv.DictReader(fh))


def profile(tier, model):
    return {r["metric"]: r for r in read(tier, model, "affect_prompt_profile.csv")}


def profile_distance(model):
    """Euclidean distance between the personal profile and each comparison
    profile, over the residualised composites; how much of the original
    distance the rewrites remove."""
    can, pai = profile("canonical", model), profile("paired", model)
    keys = [k for k in COMPOSITES if k in can and k in pai]
    p = np.array([float(can[k]["personal_mean"]) for k in keys])
    i_orig = np.array([float(can[k]["impersonal_mean"]) for k in keys])
    i_rew = np.array([float(pai[k]["impersonal_mean"]) for k in keys])
    d_orig = np.linalg.norm(p - i_orig)
    d_rew = np.linalg.norm(p - i_rew)
    return d_orig, d_rew, 100 * (1 - d_rew / d_orig)


def min_coupling_q(tier, model):
    rows = read(tier, model, "affect_preference_coupling.csv")
    qs = [(float(r["q"]), r["condition"], r["metric"], float(r["rho"]))
          for r in rows if r["q"] not in ("", "nan")]
    return min(qs)


def best_null_p(tier, model):
    """Least favourable (largest) comparison against the matched null families
    is not the headline; the paper quotes the *best* (smallest) one."""
    rows = [r for r in read(tier, model, "steering_null_tests.csv")
            if r["strategy"] == STRATEGY]
    ps = [(float(r["empirical_p_preregistered_one_sided"]), r["null_family"],
           float(r["observed_fixed_odd_component"]), float(r["null_mean"]))
          for r in rows if r["empirical_p_preregistered_one_sided"] not in ("", "nan")]
    return min(ps)


def tex_affect_profile(out):
    lines = [r"\begin{tabular}{llrrrr}", r"\toprule",
             r"Composite & Model & \multicolumn{2}{c}{Canonical P $-$ I} & "
             r"\multicolumn{2}{c}{Paired P $-$ rewrite}\\",
             r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
             r" &  & Difference & 95\% CI & Difference & 95\% CI\\", r"\midrule"]
    for c in COMPOSITES:
        for j, m in enumerate(MODELS):
            can, pai = profile("canonical", m), profile("paired", m)
            if c not in can:
                continue
            a, b = can[c], pai[c]
            first = COMP_LABEL[c] if j == 0 else ""
            lines.append(
                f"{first} & {PRETTY[m]} & {float(a['personal_minus_impersonal']):+.4f} & "
                f"[{float(a['difference_ci_low']):+.4f}, {float(a['difference_ci_high']):+.4f}] & "
                f"{float(b['personal_minus_impersonal']):+.4f} & "
                f"[{float(b['difference_ci_low']):+.4f}, {float(b['difference_ci_high']):+.4f}]\\\\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    open(out, "w").write("\n".join(lines))


def tex_mechanistic(out):
    lines = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
             r"Model & \multicolumn{2}{c}{Affect orientation} & "
             r"\multicolumn{2}{c}{Coupling $q_{\min}$} & \multicolumn{2}{c}{Best null $p$}\\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
             r" & Canonical & Paired & Canonical & Paired & Canonical & Paired\\", r"\midrule"]
    for m in MODELS:
        ao_c = float(profile("canonical", m)["residual_composite__affective_orientation"]["personal_minus_impersonal"])
        ao_p = float(profile("paired", m)["residual_composite__affective_orientation"]["personal_minus_impersonal"])
        qc, qp = min_coupling_q("canonical", m)[0], min_coupling_q("paired", m)[0]
        pc, pp = best_null_p("canonical", m)[0], best_null_p("paired", m)[0]
        lines.append(f"{PRETTY[m]} & {ao_c:.4f} & {ao_p:.4f} & {qc:.3f} & {qp:.3f} & "
                     f"{pc:.3f} & {pp:.3f}\\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(out, "w").write("\n".join(lines))


if __name__ == "__main__":
    print("== affect orientation e distancia de perfil ==")
    for m in MODELS:
        ao_c = float(profile("canonical", m)["residual_composite__affective_orientation"]["personal_minus_impersonal"])
        ao_p = float(profile("paired", m)["residual_composite__affective_orientation"]["personal_minus_impersonal"])
        d0, d1, closed = profile_distance(m)
        print(f"  {PRETTY[m]:14s} AO_can={ao_c:+.4f} AO_paired={ao_p:+.4f} | "
              f"dist_orig={d0:.5f} dist_rew={d1:.5f} fechado={closed:5.1f}%")
    print("== acoplamento afeto-decisao (menor q) ==")
    for m in MODELS:
        for tier in ["canonical", "paired"]:
            q, cond, metric, rho = min_coupling_q(tier, m)
            print(f"  {PRETTY[m]:14s} {tier:10s} q={q:.3f} rho={rho:+.3f} ({cond}, {metric.split('__')[-1]})")
    print("== steering vs nulls (melhor p) ==")
    for m in MODELS:
        for tier in ["canonical", "paired"]:
            p, fam, obs, nm = best_null_p(tier, m)
            print(f"  {PRETTY[m]:14s} {tier:10s} p={p:.3f} familia={fam} obs={obs:+.4f} null_mean={nm:+.4f}")
    tex_affect_profile(table("tab_affect_profile.tex"))
    tex_mechanistic(table("tab_mechanistic.tex"))
    print("\ntabelas escritas")
