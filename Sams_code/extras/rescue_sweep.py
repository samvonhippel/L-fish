"""
rescue_sweep.py - how many recordings should rescue an arrow?  (R = 0 means no rescue.)
For each R: held-out coverage, shuffled-order coverage and lift of the coupled composition, number of
arrows, and held-out cross-entropy (nats/event) of the weighted machines.   10% hold-out, by trial.

    python extras/rescue_sweep.py [repeats]
"""
import os, random, statistics, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
from lfish.cpr import load_unique_sessions
from lfish.coupled import Composition, DEFAULT_MODES, learn_triples, machine_from_triples
from lfish.traces import build_traces, split_by_group
from lfish.weighted import WeightedIO, cross_entropy
from crossval_study import shuffled

reps = int(sys.argv[1]) if len(sys.argv) > 1 else 15
T, _ = build_traces(load_unique_sessions(os.path.join(HERE, "..", ".."))[0])
J = [t for t in T if t.kind == "joint"]
alph = {r: sorted({s for t in J for s in t.symbols if s[0] == r}) for r in "FM"}
print(f"{'R':>3}{'arrows F/M':>12}{'coverage':>10}{'shuffled':>10}{'lift':>7}{'CE female':>11}{'CE male':>9}")
for R in (0, 5, 8, 10, 15, 20):
    out = []
    for seed in range(reps):
        tr, te = split_by_group(J, 0.10, seed); rng = random.Random(seed)
        sh = [shuffled(t, rng) for t in te for _ in range(3)]
        tri = {r: learn_triples(tr, r, 2, 0.05, DEFAULT_MODES[r], R) for r in "FM"}
        M = {r: machine_from_triples(tri[r], r, seed, DEFAULT_MODES[r]) for r in "FM"}
        comp = Composition(M["F"], M["M"])
        def cov(ts):
            ok = n = 0
            for t in ts:
                l = comp.licensed_trace(t); ok += sum(l); n += len(l)
            return ok / n
        ce = {r: cross_entropy(WeightedIO(tr, r, tri[r], alph[r], DEFAULT_MODES[r]), te, r, DEFAULT_MODES[r]) for r in "FM"}
        out.append((len(tri["F"]), len(tri["M"]), cov(te), cov(sh), ce["F"], ce["M"]))
    m = [statistics.mean(x[i] for x in out) for i in range(6)]
    print(f"{R:>3}{m[0]:6.0f}/{m[1]:<5.0f}{m[2]:10.3f}{m[3]:10.3f}{m[2]-m[3]:7.3f}{m[4]:11.3f}{m[5]:9.3f}")
