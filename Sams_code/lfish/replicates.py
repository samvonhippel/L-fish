"""
replicates.py - find recordings that look like the SAME tape coded more than once.

Why: file names and headers do not reliably say which files cover the same session (some say "second
coding", "2nd time coding", or are a later recoding by another hand under a different name).  So we
compare CONTENT.  For every pair of male files of similar length, take the onset times of every key
press, histogram all pairwise onset differences (same key, within +-60 s), and look for one offset
where far more onsets coincide (within +-1 s) than the background level.  A real pair of codings of
one tape shows a sharp peak (usually a clock shift of a few seconds); unrelated sessions do not.

match = (onsets that coincide at the best offset) / (events in the shorter file).
Pairs are reported, never merged: for now every recording is treated as independent evidence.
The match rate also measures how well two observers agree on one tape.
"""
from __future__ import annotations

import itertools, json, os
from collections import defaultdict
from typing import List

import numpy as np

from .traces import role_of

BINS = np.arange(-60, 61, 1.0)


def _onsets(x):
    d = defaultdict(list)
    for i in x.intervals:
        d[i.key].append(i.start / x.ticks_per_second)
    return {k: np.array(sorted(v)) for k, v in d.items()}


def _peak(a, b):
    """(coinciding onsets at the best offset, background level, that offset in seconds)"""
    h = np.zeros(len(BINS) - 1)
    for k in set(a) & set(b):
        A, B = a[k], b[k]
        lo, hi = np.searchsorted(B, A - 60), np.searchsorted(B, A + 60)
        for i in range(len(A)):
            if hi[i] > lo[i]:
                h += np.histogram(B[lo[i]:hi[i]] - A[i], BINS)[0]
    w = h[:-2] + h[1:-1] + h[2:]                         # +-1 s window
    j = int(np.argmax(w))
    return float(w[j]), float(np.median(w)) + 1.0, float(BINS[j + 1] + 0.5)


def find_replicates(sessions, min_events: int = 30, min_match: float = 0.3, min_ratio: float = 4.0) -> List[dict]:
    M = [x for x in sessions if role_of(x) != "F" and len(x.intervals) >= min_events]
    on = {x.name: _onsets(x) for x in M}
    out = []
    for a, b in itertools.combinations(M, 2):
        la, lb = len(a.intervals), len(b.intervals)
        if max(la, lb) > 1.6 * min(la, lb):
            continue
        p, bg, off = _peak(on[a.name], on[b.name])
        m = p / min(la, lb)
        if m >= min_match and p >= min_ratio * bg:
            out.append({"a": a.name, "b": b.name, "events_a": la, "events_b": lb,
                        "match": round(m, 2), "clock_offset_s": off, "header_a": a.header[:70], "header_b": b.header[:70]})
    return sorted(out, key=lambda r: -r["match"])


def write_replicates(sessions, out_dir: str) -> List[dict]:
    reps = find_replicates(sessions)
    json.dump(reps, open(os.path.join(out_dir, "replicate_report.json"), "w"), indent=1)
    with open(os.path.join(out_dir, "replicate_report.txt"), "w") as f:
        f.write("Pairs of recordings whose key presses coincide (same key, within 1 s) at one clock offset: the same tape coded more than once.\n"
                "They are NOT merged; every recording is treated as independent evidence for now.\n"
                "match = share of the shorter file's events that coincide; 1 - match is a rough observer disagreement.\n\n")
        for r in reps:
            f.write(f"{r['match']:.2f}  offset {r['clock_offset_s']:+.1f}s  {r['a']} ({r['events_a']}) ~ {r['b']} ({r['events_b']})\n"
                    f"      {r['header_a']}\n      {r['header_b']}\n")
    return reps
