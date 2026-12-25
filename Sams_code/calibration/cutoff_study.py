"""
cutoff_study.py - how the noise rule (machines.DEFAULT / DEFAULT_COMMON) was chosen.

Run from the Sams_code folder:   PYTHONPATH=. python calibration/cutoff_study.py
(a few minutes; it re-reads the .CPR files like run.py does.)

Method: 10-fold cross-validation, 3 shuffles.  Folds are made by TRIAL / animal (Trace.group), so a
trial's left-male and right-male traces, which share one female, are never split between training and
test.  The female stream is counted once per trial (machines.project).  For each candidate rule, learn
the arrows on nine tenths of the recordings and score the held-out tenth: mean -log P(next | last)
in nats per event, with P from the kept arrows' training counts and 2% of the probability spread
uniformly (so an arrow wrongly removed costs log(1/0.02), not infinity).

Part 1  share cutoff x minimum number of independent recordings.
Part 2  the either-end COVERAGE rule used for the common machines (source exits or target entries).
Part 3  an order-2 Markov reference (last two behaviours).
"""
import math, os, random
from collections import Counter, defaultdict

from lfish.cpr import load_unique_sessions
from lfish.machines import project
from lfish.traces import build_traces

EPS = 0.02
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sessions, _ = load_unique_sessions(ROOT)
traces, _ = build_traces(sessions, collapse_repeats=True)     # self-loops removed, as in run.py


def pairs(T):
    for t in T:
        yield from zip(t.symbols, t.symbols[1:])


def counts(T):
    """transition counts and the number of independent recordings (groups) containing each."""
    c, rec = Counter(), defaultdict(set)
    for t in T:
        for a, b in zip(t.symbols, t.symbols[1:]):
            c[(a, b)] += 1
            rec[(a, b)].add(t.group)
    return c, {k: len(v) for k, v in rec.items()}


def share_keep(T, theta, r):
    c, rec = counts(T)
    arr, dep = Counter(), Counter()
    for (a, b), n in c.items():
        arr[b] += n; dep[a] += n
    return {k: n for k, n in c.items() if rec[k] >= r and max(n / arr[k[1]], n / dep[k[0]]) >= theta}


def cover_keep(T, cov, r):
    """COMMON arrows: an arrow is kept if it is among the commonest exits of its source (until they cover
    `cov` of its departures) OR among the commonest entries of its target (until they cover `cov` of its arrivals)."""
    c, rec = counts(T)
    ok = {k: n for k, n in c.items() if rec[k] >= r}

    def top(groupkey):
        by = defaultdict(list)
        for k, n in ok.items():
            by[groupkey(k)].append((n, k))
        kept = set()
        for lst in by.values():
            lst.sort(key=lambda x: (-x[0], x[1]))
            tot = sum(n for n, _ in lst); cum = 0
            for n, k in lst:
                if cum / tot >= cov:
                    break
                kept.add(k); cum += n
        return kept
    return {k: ok[k] for k in top(lambda k: k[0]) | top(lambda k: k[1])}


def score(T, keep, alph):
    out = Counter()
    for (a, b), n in keep.items():
        out[a] += n
    u = 1 / len(alph); ll = N = 0
    for a, b in pairs(T):
        p = (1 - EPS) * (keep.get((a, b), 0) / out[a] if out[a] else u) + EPS * u
        ll -= math.log(p); N += 1
    return ll, N


def folds(T, rep):
    groups = sorted({t.group for t in T})
    random.Random(rep).shuffle(groups)
    for f in range(10):
        test_g = set(groups[f::10])
        yield [t for t in T if t.group not in test_g], [t for t in T if t.group in test_g]


def cv(T, rule):
    """rule(train) -> keep dict; returns mean nats/event, mean number of arrows, held-out transitions explained."""
    alph = sorted({x for t in T for x in t.symbols})
    ll = N = hit = narr = 0
    for rep in range(3):
        for train, test in folds(T, rep):
            keep = rule(train)
            a, b = score(test, keep, alph)
            ll += a; N += b; narr += len(keep)
            hit += sum(k in keep for k in pairs(test))
    return ll / N, narr / 30, hit / N


for role in "FM":
    T = project(traces, role)
    print(f"\n=== {'female' if role == 'F' else 'male'}: {len(T)} recordings, {len({t.group for t in T})} independent groups")
    THETAS, RS = [0, .01, .02, .03, .05, .08, .10], [1, 2, 3, 5, 10]
    print("Part 1: held-out nats/event (arrows) by share cutoff (rows) and minimum recordings (columns)")
    print("theta\\r " + " ".join(f"{r:>12}" for r in RS))
    for th in THETAS:
        row = []
        for r in RS:
            m, n, _ = cv(T, lambda tr: share_keep(tr, th, r))
            row.append(f"{m:.4f}/{n:4.0f}")
        print(f"{th:>6.0%} " + " ".join(row))
    print("Part 2: either-end coverage rule (minimum 2 recordings): coverage, nats/event, arrows, held-out transitions explained")
    for cov in (.90, .95, .98, .99, .995, 1.0):
        m, n, h = cv(T, lambda tr: cover_keep(tr, cov, 2))
        print(f"  {cov:.3f}  {m:.4f}  {n:5.1f}  {h:.4f}")
    # Part 3: order-2 reference (backs off to order 1 for unseen contexts)
    alph = sorted({x for t in T for x in t.symbols}); u = 1 / len(alph); ll = N = 0
    for rep in range(3):
        for train, test in folds(T, rep):
            c1, o1, c2, o2 = Counter(), Counter(), Counter(), Counter()
            for t in train:
                s = t.symbols
                for a, b in zip(s, s[1:]): c1[(a, b)] += 1; o1[a] += 1
                for a, b, c in zip(s, s[1:], s[2:]): c2[(a, b, c)] += 1; o2[(a, b)] += 1
            for t in test:
                s = t.symbols
                for k in range(1, len(s) - 1):
                    z, a, b = s[k - 1], s[k], s[k + 1]
                    base = c1[(a, b)] / o1[a] if o1[a] else u
                    p = (1 - EPS) * (c2[(z, a, b)] / o2[(z, a)] if o2[(z, a)] else base) + EPS * u
                    ll -= math.log(p); N += 1
    m1, _, _ = cv(T, lambda tr: share_keep(tr, 0, 1))
    print(f"Part 3: order-1 (all arrows) {m1:.4f}; order-2 Markov {ll / N:.4f}")
