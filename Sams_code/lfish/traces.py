"""
traces.py - turn parsed CPR sessions into behaviour *traces* (sequences of opaque symbols).

What the repo's data actually is (established by audit, see docs):
  * Each file records ONE animal: behaviours never overlap in time within a file.
  * A courtship trial (COURT) = a female file + a left-male file + a right-male file, all
    covering the same 30-minute window (matched by tank, female, date and clock window).
  * PARENT and PCOURT sessions are a single male on his own (no partner).

A *joint trace* interleaves the partner files of one trial by onset time and tags each
symbol with who produced it ("F:k17", "M:k30").  That is the sheet's I/O machine
P = (I, O, S, T) read as one DFA over  Sigma = I union O:  an F-symbol is an input to the
male, an M-symbol is his output.  A *solo trace* is a male alone ("M:k30" only).

Behaviours stay opaque key codes inside the learners; the keyboard letter is only a display
label added when pictures are drawn (machines.py).  No behaviour meaning is assumed.

NOISE CLEANING that happens here (the rest is in teachers.py):
  * duplicate files are removed by content hash (cpr.load_unique_sessions);
  * `merge_gap_s`  merges a key re-pressed within a few seconds (bounce / double entry);
  * `collapse_repeats` turns "A A A" into "A" (default off);
  * `min_file_share` drops keys present in almost no files (default 0 = keep every key,
    so rare real behaviours are never discarded here);
  * recordings are split train/test BY TRIAL (split_by_group) so a female seen in two
    males' traces can never leak from training into testing.
Best practice: every cleaning step is a named, reported option, never a silent edit.
"""
from __future__ import annotations

import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .cpr import Session


@dataclass
# One sequence of behaviours: symbols ('F:k17' / 'M:k30'), onset times and (joint traces) end times.
class Trace:
    id: str
    group: str                      # trials / animals that must not straddle train and test
    kind: str                       # "joint" (female + male), "solo" (male alone)
    symbols: Tuple[str, ...]
    times: Tuple[float, ...]        # onset time in seconds, aligned with symbols
    source_files: Tuple[str, ...] = ()
    ends: Tuple[float, ...] = ()    # offset time in seconds (joint traces only; () = unknown)

    def __len__(self):
        return len(self.symbols)


# Coding-control keys (space bar = error, Shift R / Shift L = which male, for manual corrections): never behaviours.
CONTROL_KEYS = {"k56": "space bar = coding error", "k53": "Shift R = right male (manual correction marker)",
                "k41": "Shift L = left male (manual correction marker)"}

# Key presses deliberately left out of the machines, with the reason.  They are counted in the
# BuildReport (dropped_off_repertoire -> results_final/data_summary.json), never silently removed.
EXCLUDED_KEYS = {}      # nothing is removed for now.  (Male key 22, the female's flee key, was left out earlier: 10 events in 3 recordings;
                        # to leave it out again add ("M", "k22"): "reason" here.)


@dataclass
# Counters describing what build_traces dropped or merged, so nothing is silent.
class BuildReport:
    n_sessions: int = 0
    n_traces: int = 0
    dropped_off_repertoire: Counter = field(default_factory=Counter)   # (role, key) -> events
    merged_repeats: int = 0
    male_without_female_file: List[str] = field(default_factory=list)   # males in the courtship folder with no female file (kept as solo traces)
    recoded_sessions: List[str] = field(default_factory=list)           # header says "2nd time coding": the same tape coded again
    collapsed_repeats: int = 0                                          # repeated presses of one animal's same key folded into one bout
    unpaired: List[str] = field(default_factory=list)


# (date, clock window) from a header; used to match a female's file with her male partners' files.
def _window(header: str):
    m = re.search(r"(\d{1,2}-\d{1,2}-\d{2}),\s*([\d:]+-[\d:]+)", header)
    return m.groups() if m else (None, None)


def role_of(s: Session) -> str:
    """'F' for a female's file, 'M' for a male's (from the header; the keys are not used)."""
    return "M" if s.meta.get("male_side") else ("F" if "female" in s.header.lower() and s.phase == "COURT" else "M")


def repertoire(sessions: Sequence[Session], min_file_share: float = 0.02) -> Dict[str, set]:
    """Keys each role is *normally* coded with: keys present in >= min_file_share of that
    role's files.  Stray keys outside it (observer slips) are dropped as noise."""
    files: Dict[str, int] = Counter()
    seen: Dict[str, Counter] = defaultdict(Counter)
    for s in sessions:
        r = role_of(s)
        files[r] += 1
        for k in {i.key for i in s.intervals}:
            seen[r][k] += 1
    return {r: {k for k, c in seen[r].items() if c / files[r] >= min_file_share} for r in files}


def _events(s: Session, role: str, rep: set, merge_gap_s: float, report: BuildReport, with_ends: bool = False):
    """Onsets (time_s, 'R:key') for one file, after repertoire filtering and bounce merging."""
    ivs = sorted(s.intervals, key=lambda i: (i.start, i.end))
    kept = []
    for iv in ivs:
        if iv.key not in rep or (role, iv.key) in EXCLUDED_KEYS or iv.key in CONTROL_KEYS:
            report.dropped_off_repertoire[(role, iv.key)] += 1
            continue
        kept.append(iv)
    out = []
    prev = None
    for iv in kept:
        if (prev is not None and merge_gap_s > 0 and iv.key == prev.key
                and (iv.start - prev.end) / s.ticks_per_second <= merge_gap_s):
            report.merged_repeats += 1          # same key pressed again almost at once:
            prev = iv                            # treat as one bout (extend, no new onset)
            if with_ends:
                out[-1] = (out[-1][0], out[-1][1], iv.end / s.ticks_per_second)
            continue
        out.append((iv.start / s.ticks_per_second, f"{role}:{iv.key}", iv.end / s.ticks_per_second) if with_ends
                   else (iv.start / s.ticks_per_second, f"{role}:{iv.key}"))
        prev = iv
    return out


def collapse_runs(syms: Sequence[str], times: Sequence[float]):
    """Collapse runs of the identical symbol into one (bout-level view)."""
    os_, ot = [], []
    for a, t in zip(syms, times):
        if not os_ or os_[-1] != a:
            os_.append(a)
            ot.append(t)
    return tuple(os_), tuple(ot)


# Self-loops (a -> a) are removed for now: consecutive presses of the SAME key by the SAME animal are one bout of that
# behaviour.  It is done per animal, so a female press between two male presses does not hide the male's repeat.  The bout
# starts at the first press and ends when the last press of the run ends.  About half of all male transitions (49%) and 38%
# of the female's were such repeats, which can be one long behaviour pressed repeatedly rather than separate acts.
def collapse_per_animal(ev, report: "BuildReport"):
    out, last = [], {}
    for t, a, e in ev:
        r = a[0]
        if r in last and out[last[r]][1] == a:
            out[last[r]] = (out[last[r]][0], a, max(out[last[r]][2], e))
            report.collapsed_repeats += 1
            continue
        last[r] = len(out)
        out.append((t, a, e))
    return out


# build_traces: the whole "recordings -> sequences" step.
#   COURT trials: pair the female file with each male file of the same tank/female/date/clock
#   window, merge their events by onset time (ties broken by label so the result is
#   deterministic), tag each event F:/M:.   Everything else: one male alone (M: only).
def build_traces(sessions: Sequence[Session], merge_gap_s: float = 0.0, collapse_repeats: bool = False,
                 min_file_share: float = 0.0, min_len: int = 2, lag_s: float = 0.0
                 ) -> Tuple[List[Trace], BuildReport]:
    """lag_s shifts the female clock relative to the male's (sensitivity analysis)."""
    report = BuildReport(n_sessions=len(sessions))
    report.recoded_sessions = [x.name for x in sessions if any(w in x.header.lower() for w in ("2nd time coding", "second coding"))]
    rep = repertoire(sessions, min_file_share)
    traces: List[Trace] = []

    court = [s for s in sessions if s.phase == "COURT"]
    trials: Dict[tuple, Dict[str, list]] = defaultdict(lambda: {"F": [], "L": [], "R": []})
    for s in court:
        d, w = _window(s.header)
        key = (s.meta.get("tank"), s.meta.get("female"), d, w)
        if role_of(s) == "F":
            trials[key]["F"].append(s)
        elif s.meta.get("male_side") == "left":
            trials[key]["L"].append(s)
        elif s.meta.get("male_side") == "right":
            trials[key]["R"].append(s)
        else:
            report.unpaired.append(s.name)

    for key, g in sorted(trials.items(), key=lambda kv: str(kv[0])):
        tid = "trial[" + "|".join(str(x) for x in key) + "]"
        females = [s for s in g["F"] if s.intervals]
        for side in ("L", "R"):
            for m in g[side]:
                if not females:                      # a male coded alone in the courtship folder
                    report.male_without_female_file.append(m.name)
                    ev = _events(m, "M", rep["M"], merge_gap_s, report, True)
                    if collapse_repeats:
                        ev = collapse_per_animal(ev, report)
                    sy = tuple(a for _, a, _ in ev); tm = tuple(t for t, _, _ in ev)
                    if len(sy) >= min_len:           # still data: keep it as a solo trace
                        # Own id and group per FILE (not per header key): files whose header has no parseable
                        # date/window would otherwise all share one id.  For now every recording is treated as
                        # independent, although some may be the same tape coded twice (see recoded_sessions).
                        sid = f"{tid}:{side}:alone:{m.name}"
                        traces.append(Trace(sid, sid, "solo", sy, tm, (m.name,)))
                    continue
                f = females[0]
                ev = [(t + lag_s, a, e + lag_s) for t, a, e in _events(f, "F", rep["F"], merge_gap_s, report, True)]
                ev += _events(m, "M", rep["M"], merge_gap_s, report, True)
                ev.sort(key=lambda x: (x[0], x[1]))            # tie: deterministic by label
                if collapse_repeats:
                    ev = collapse_per_animal(ev, report)
                syms = tuple(a for _, a, _ in ev)
                times = tuple(t for t, _, _ in ev)
                ends = tuple(e for _, _, e in ev)
                if len(syms) >= min_len:
                    traces.append(Trace(f"{tid}:{side}", tid, "joint", syms, times, (f.name, m.name), ends))

    for s in sessions:
        if s.phase == "COURT":
            continue
        ev = _events(s, "M", rep["M"], merge_gap_s, report, True)
        if collapse_repeats:
            ev = collapse_per_animal(ev, report)
        syms = tuple(a for _, a, _ in ev)
        times = tuple(t for t, _, _ in ev)
        if len(syms) >= min_len:
            grp = f"{s.phase}:tank{s.meta.get('tank')}:{s.meta.get('male_side')}:trial{s.meta.get('trial')}"
            traces.append(Trace(f"{s.phase}:{s.name}", grp, "solo", syms, times, (s.name,)))
    report.n_traces = len(traces)
    return traces, report


def split_by_group(traces: Sequence[Trace], test_fraction: float = 0.25, seed: int = 0
                   ) -> Tuple[List[Trace], List[Trace]]:
    """Group-wise split: all traces of one trial/animal land on the same side, so a female
    who appears in both her partners' traces can never leak from train into test."""
    groups = sorted({t.group for t in traces})
    rng = random.Random(seed)
    rng.shuffle(groups)
    n_test = max(1, round(test_fraction * len(groups)))
    test_groups = set(groups[:n_test])
    train = [t for t in traces if t.group not in test_groups]
    test = [t for t in traces if t.group in test_groups]
    return train, test


# Sorted set of every symbol that occurs.
def alphabet_of(traces: Sequence[Trace]) -> Tuple[str, ...]:
    return tuple(sorted({a for t in traces for a in t.symbols}))
