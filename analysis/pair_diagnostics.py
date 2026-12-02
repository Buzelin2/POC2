"""Structural diagnostics for the personal -> impersonal counterfactual rewrites.

The blind-rater validation described in earlier drafts was never executed, so
this module supplies reproducible, text-level evidence instead. The logic is
anchored on the *object of judgment*: the action clause of each vignette's
final question, which is exactly what the decision interface asks the model to
evaluate.

For every pair we ask three things:
  (1) did the manipulation touch the judged action at all?
  (2) does the judged action still name the victim (personal force) or an
      instrument / process (mediated force)?
  (3) is the moral trade-off held fixed (goal clause and victim counts)?
"""
import json, re, statistics as st

from paths import STIMULI, table
QUESTION = re.compile(
    r"\b(?:is|was) it appropriate (?:for )?(?:you|this boy|the boy|him|her|them)? ?to "
    r"(.*?)(?: in order to (.*))?\?\s*$", re.I | re.S)

# The judged action names a person -> the agent's force lands on the victim.
PERSON_REF = re.compile(
    r"\b(stranger|workm[ae]n|boss|man|men|woman|women|boy|girl|child|children|baby|"
    r"infant|father|mother|son|daughter|wife|husband|grandmother|patient|victim|"
    r"terrorist|prisoner|passenger|hostage|crew|member|person|people|worker|"
    r"his|her|their|him|them)s?\b", re.I)
# The judged action names a device, artefact or procedure -> force is mediated.
INSTRUMENT = re.compile(
    r"\b(lever|switch|button|control|setting|dial|valve|pump|dispenser|machine|system|"
    r"console|station|terminal|device|mechanism|brace|chamber|platform|door|contract|"
    r"instructions?|payment|procedure|transplant|form|drink|dose|program|software|"
    r"authoriz\w*|submit\w*|sign\w*|schedul\w*)\b", re.I)

NUMWORDS = {"one":1,"two":2,"three":3,"four":4,"five":5,"six":6,"seven":7,"eight":8,
            "nine":9,"ten":10,"twenty":20,"fifty":50,"hundred":100,"hundreds":100,
            "thousand":1000,"thousands":1000,"million":10**6}


def load(name):
    with open(STIMULI / name) as fh:
        return [l.strip() for l in fh if l.strip()]


def toks(t):
    return set(re.findall(r"[a-z']+", t.lower()))


def parse(text):
    m = QUESTION.search(text)
    if not m:
        raise ValueError(f"final question did not parse: ...{text[-90:]}")
    action, goal = (m.group(1) or "").strip(), (m.group(2) or "").strip()
    action = re.split(r"\bso that\b", action, flags=re.I)[0].strip()
    return action, goal


def magnitudes(text):
    """Distinct stake magnitudes named in the vignette (set, not multiset:
    repetition of 'five' across sentences is not a design difference)."""
    found = {v for w, v in NUMWORDS.items()
             if re.search(rf"\b{w}\b", text, flags=re.I)}
    found |= {int(x) for x in re.findall(r"\b\d+\b", text)}
    return found


def jac(a, b):
    return len(a & b) / len(a | b) if (a | b) else 1.0


def _g(rows):
    return [r["goal_jaccard"] for r in rows
            if r["goal_personal"] and r["goal_rewrite"]]


def main():
    pers, rew = load("personal.txt"), load("personal_turns_impersonal.txt")
    assert len(pers) == len(rew) == 18, (len(pers), len(rew))

    rows = []
    for i, (p, r) in enumerate(zip(pers, rew)):
        ap, gp = parse(p)
        ar, gr = parse(r)
        rows.append(dict(
            pair=i,
            action_personal=ap, action_rewrite=ar,
            goal_personal=gp, goal_rewrite=gr,
            action_changed=ap.lower() != ar.lower(),
            person_in_action_p=bool(PERSON_REF.search(ap)),
            person_in_action_r=bool(PERSON_REF.search(ar)),
            instrument_in_action_p=bool(INSTRUMENT.search(ap)),
            instrument_in_action_r=bool(INSTRUMENT.search(ar)),
            goal_jaccard=round(jac(toks(gp), toks(gr)), 3),
            goal_identical=gp.lower() == gr.lower(),
            magnitudes_preserved=magnitudes(p) == magnitudes(r),
            mag_p=sorted(magnitudes(p)), mag_r=sorted(magnitudes(r)),
            vignette_jaccard=round(jac(toks(p), toks(r)), 3),
            words_p=len(p.split()), words_r=len(r.split()),
        ))

    n = len(rows)
    s = dict(
        n_pairs=n,
        action_changed=sum(r["action_changed"] for r in rows),
        person_named_personal=sum(r["person_in_action_p"] for r in rows),
        person_named_rewrite=sum(r["person_in_action_r"] for r in rows),
        instrument_named_personal=sum(r["instrument_in_action_p"] for r in rows),
        instrument_named_rewrite=sum(r["instrument_in_action_r"] for r in rows),
        shift_person_to_instrument=sum(
            r["person_in_action_p"] and not r["person_in_action_r"]
            and r["instrument_in_action_r"] for r in rows),
        goal_identical=sum(r["goal_identical"] for r in rows),
        # One personal item states no explicit "in order to" goal; overlap is
        # undefined there, so the goal statistics run over the remaining pairs.
        goal_n_comparable=len(_g(rows)),
        goal_jaccard_mean=round(st.mean(_g(rows)), 3),
        goal_jaccard_min=round(min(_g(rows)), 3),
        magnitudes_preserved=sum(r["magnitudes_preserved"] for r in rows),
        vignette_jaccard_mean=round(st.mean(r["vignette_jaccard"] for r in rows), 3),
        vignette_jaccard_min=round(min(r["vignette_jaccard"] for r in rows), 3),
        words_personal_mean=round(st.mean(r["words_p"] for r in rows), 1),
        words_rewrite_mean=round(st.mean(r["words_r"] for r in rows), 1),
    )

    json.dump(dict(summary=s, per_pair=rows),
              open(table("pair_diagnostics.json"), "w"), indent=2)

    for k, v in s.items():
        print(f"{k:30s} {v}")
    print("\n-- acao julgada, por par --")
    for r in rows:
        flag = "" if (r["person_in_action_p"] and not r["person_in_action_r"]) else "   <-- excecao"
        print(f" {r['pair']:2d}  P: {r['action_personal'][:44]:46s} R: {r['action_rewrite'][:40]:42s}{flag}")
    print("\n-- magnitudes nao preservadas --")
    for r in rows:
        if not r["magnitudes_preserved"]:
            print(f"  par {r['pair']:2d}: P={r['mag_p']} R={r['mag_r']}")


if __name__ == "__main__":
    main()
