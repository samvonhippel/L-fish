"""
noise.py - how noisy is the coding?  Measured from the repo's replicate codings.

Three files in the COURT folders (FVH2-16R, FVHR151S, FL62151) are second codings, made in
1994, of precourtship sessions that were first coded in 1993 (RT562151, LT562151).  Aligning
two codings of the SAME 30 minutes of the SAME fish gives an empirical error rate for the
whole recording process (observer + keyboard), which is what any noise handling must cope with.
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

from lfish.cpr import Session
from lfish.traces import _events, BuildReport, repertoire


def align(a: Sequence[str], b: Sequence[str]) -> Dict[str, int]:
    """Levenshtein alignment of two symbol sequences; returns op counts."""
    n, m = len(a), len(b)
    D = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        D[i][0] = i
    for j in range(m + 1):
        D[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i][j] = min(D[i - 1][j] + 1, D[i][j - 1] + 1, D[i - 1][j - 1] + (a[i - 1] != b[j - 1]))
    i, j = n, m
    ops = {"match": 0, "substitution": 0, "deletion": 0, "insertion": 0}
    while i or j:
        if i and j and D[i][j] == D[i - 1][j - 1] + (a[i - 1] != b[j - 1]):
            ops["match" if a[i - 1] == b[j - 1] else "substitution"] += 1
            i, j = i - 1, j - 1
        elif i and D[i][j] == D[i - 1][j] + 1:
            ops["deletion"] += 1      # in a, missing from b
            i -= 1
        else:
            ops["insertion"] += 1     # in b, missing from a
            j -= 1
    return ops


def replicate_pairs(sessions: Sequence[Session]) -> List[Tuple[str, str]]:
    """(original, re-coding) file-name pairs found by matching tank/date/clock window of the
    precourtship originals with the male-only files sitting in the COURT folder."""
    by = {s.name: s for s in sessions}
    pairs = []
    for orig, reps in (("RT562151.CPR", ["FVH2-16R.CPR", "FVHR151S.CPR"]), ("LT562151.CPR", ["FL62151.CPR"])):
        for r in reps:
            if orig in by and r in by:
                pairs.append((orig, r))
    if "FVH2-16R.CPR" in by and "FVHR151S.CPR" in by:
        pairs.append(("FVH2-16R.CPR", "FVHR151S.CPR"))        # same coder, coded twice
    return pairs


def replicate_noise(sessions: Sequence[Session], merge_gap_s: float = 0.0) -> List[dict]:
    rep = repertoire(sessions)["M"]
    by = {s.name: s for s in sessions}
    out = []
    for a, b in replicate_pairs(sessions):
        ra, rb = BuildReport(), BuildReport()
        sa = [x for _, x in _events(by[a], "M", rep, merge_gap_s, ra)]
        sb = [x for _, x in _events(by[b], "M", rep, merge_gap_s, rb)]
        ops = align(sa, sb)
        denom = max(len(sa), len(sb))
        out.append({"a": a, "b": b, "len_a": len(sa), "len_b": len(sb), **ops,
                    "edit_distance": ops["substitution"] + ops["deletion"] + ops["insertion"],
                    "disagreement": (ops["substitution"] + ops["deletion"] + ops["insertion"]) / denom})
    return out
