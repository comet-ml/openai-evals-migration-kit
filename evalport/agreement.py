"""How often a recreated judge agrees with the original run's labels."""

from typing import Optional


def compare(original: list[str], recreated: list[Optional[str]]) -> dict:
    """Agreement and Cohen's kappa. A missing verdict (None) counts as a disagreement."""
    if len(original) != len(recreated) or not original:
        raise ValueError("need the same, non-zero number of original and recreated labels")
    n = len(original)
    agree = sum(o == r for o, r in zip(original, recreated))
    labels = sorted(set(original) | {r for r in recreated if r is not None} | ({"(none)"} if None in recreated else set()))
    rec = [r if r is not None else "(none)" for r in recreated]
    p_o = agree / n
    p_e = sum((original.count(lab) / n) * (rec.count(lab) / n) for lab in labels)
    kappa = (p_o - p_e) / (1 - p_e) if p_e < 1 else 1.0
    flips = {}
    for o, r in zip(original, rec):
        if o != r:
            flips[f"{o} -> {r}"] = flips.get(f"{o} -> {r}", 0) + 1
    return {"n": n, "agree": agree, "agreement": round(p_o, 3), "kappa": round(kappa, 3),
            "missing": recreated.count(None), "changes": flips}
