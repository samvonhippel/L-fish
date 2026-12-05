"""
weighted_study.py - score the machines by held-out cross-entropy (nats/event) against Markov baselines.

Repeated random hold-out (10% of trials, by trial), 40 repeats, courtship trials with both animals.
For each animal:  order-0/1/2 Markov on its own sequence | reactive acceptor + probabilities
(rule variants: current; or keep an arrow also when seen in >= R recordings).

    python extras/weighted_study.py [repeats]
"""
import os, sys, statistics
from collections import Counter, defaultdict
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from lfish.cpr import load_unique_sessions
from lfish.coupled import DEFAULT_MODES, io_events, NONE
from lfish.traces import build_traces, split_by_group
from lfish.weighted import WeightedIO, Markov, cross_entropy, markov_cross_entropy

def triples_rule(traces, role, mode, min_rec=2, p=0.05, rescue=None):
    """Current noise rule; with `rescue`=R, an arrow seen in >= R recordings is kept regardless of share."""
    c, sup, arr = Counter(), defaultdict(set), Counter()
    for k, t in enumerate(traces):
        for a, i, b in io_events(t, role, mode):
            c[(a, i, b)] += 1; sup[(a, i, b)].add(k); arr[(i, b)] += 1
    keep = set()
    for x, n in c.items():
        a, i, b = x
        if len(sup[x]) < min_rec: continue
        if a is NONE or n / arr[(i, b)] >= p or (rescue and len(sup[x]) >= rescue): keep.add(x)
    return keep

import math, random
class Backoff:
    """P(b | own last a, partner input i), smoothed toward P(b | a): the unpruned reactive model."""
    def __init__(self, tr, role, mode, alph, lam=5.0):
        self.mk, self.lam, self.A = Markov(tr, role, 1, alph), lam, alph
        self.cabi, self.cai = Counter(), Counter()
        for t in tr:
            for a, i, b in io_events(t, role, mode):
                if a is not NONE: self.cabi[(a, i, b)] += 1; self.cai[(a, i)] += 1
    def prob(self, a, i, b):
        return (self.cabi[(a, i, b)] + self.lam * self.mk.p((a,), b)) / (self.cai[(a, i)] + self.lam)
reps = int(sys.argv[1]) if len(sys.argv) > 1 else 40
T, _ = build_traces(load_unique_sessions(os.path.join(HERE, "..", ".."))[0])
J = [t for t in T if t.kind == "joint"]
alph = {r: sorted({s for t in J for s in t.symbols if s[0] == r}) for r in "FM"}
variants = [("current rule", None), ("+ keep if >=10 recordings", 10), ("+ keep if >=5 recordings", 5)]
res = defaultdict(list)
for seed in range(reps):
    tr, te = split_by_group(J, 0.10, seed)
    for r in "FM":
        for k in (0, 1, 2):
            res[(r, f"Markov order {k} (own history only)")].append(markov_cross_entropy(Markov(tr, r, k, alph[r]), te, r))
        bo = Backoff(tr, r, DEFAULT_MODES[r], alph[r])
        res[(r, "reactive, NO pruning, smoothed to order-1 (partner used)")].append(cross_entropy(bo, te, r, DEFAULT_MODES[r]))
        own = Backoff(tr, r, DEFAULT_MODES[r], alph[r], lam=1e9)          # lam huge => partner ignored
        res[(r, "same model, partner IGNORED (= order-1 Markov)")].append(cross_entropy(own, te, r, DEFAULT_MODES[r]))
        for name, resc in variants:
            m = WeightedIO(tr, r, triples_rule(tr, r, DEFAULT_MODES[r], rescue=resc), alph[r], DEFAULT_MODES[r])
            res[(r, f"reactive acceptor+probs, {name}")].append(cross_entropy(m, te, r, DEFAULT_MODES[r]))
for r, nm in (("F", "FEMALE"), ("M", "MALE")):
    print(nm, "held-out cross-entropy, nats/event (mean over %d repeats, sd)" % reps)
    for (rr, name), v in res.items():
        if rr == r: print(f"  {name:<52}{statistics.mean(v):7.3f}  ({statistics.pstdev(v):.3f})")
