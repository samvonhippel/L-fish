"""
memory_study.py - does remembering more than one past behaviour predict held-out behaviour better?

Run from the Sams_code folder:   PYTHONPATH=. python calibration/memory_study.py
Same protocol as cutoff_study.py (10 folds x 3 shuffles, folds by trial/animal, female stream once per
trial, 2% uniform leak).  For `past` = 1, 2, 3 the machine keeps every window of past+1 behaviours seen in
>= 2 independent training recordings (the FULL-machine rule); the score is the mean -log P(next | last
`past` behaviours) in nats per event on the held-out tenth, P from the kept windows' training counts.
A context never seen in training gets the uniform distribution (the machine has no opinion there).
"""
import math, os, random
from collections import Counter, defaultdict
from lfish.cpr import load_unique_sessions
from lfish.machines import project
from lfish.traces import build_traces

EPS = 0.02
sessions, _ = load_unique_sessions(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
traces, _ = build_traces(sessions)


def grams(T, n):
    for t in T:
        s = t.symbols
        for i in range(len(s) - n + 1):
            yield t.group, tuple(s[i:i + n])


def keep_windows(train, past):
    cnt, rec = Counter(), defaultdict(set)
    for g, w in grams(train, past + 1):
        cnt[w] += 1; rec[w].add(g)
    return {w: n for w, n in cnt.items() if len(rec[w]) >= 2}


def cv(T, past):
    alph = sorted({x for t in T for x in t.symbols}); u = 1 / len(alph)
    ll = N = hit = narr = 0
    groups = sorted({t.group for t in T})
    for rep in range(3):
        random.Random(rep).shuffle(groups)
        for f in range(10):
            test_g = set(groups[f::10])
            train = [t for t in T if t.group not in test_g]; test = [t for t in T if t.group in test_g]
            keep = keep_windows(train, past)
            out = Counter()
            for w, n in keep.items():
                out[w[:-1]] += n
            narr += len(keep)
            for _, w in grams(test, past + 1):
                p = (1 - EPS) * (keep.get(w, 0) / out[w[:-1]] if out[w[:-1]] else u) + EPS * u
                ll -= math.log(p); N += 1; hit += w in keep
    return ll / N, narr / 30, hit / N


for name, T in (("female", project(traces, "F")), ("male", project(traces, "M")), ("combined", list(traces))):
    print(f"\n=== {name}: {len(T)} recordings")
    print("past  nats/event  windows kept  held-out transitions explained")
    for past in (1, 2, 3):
        m, n, h = cv(T, past)
        print(f"{past:>4}  {m:9.4f}  {n:12.1f}  {h:.4f}")
