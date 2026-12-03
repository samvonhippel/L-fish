"""
consensus_study.py - build the "average" machine from repeated 5% hold-outs and compare it with the
single full-data machine.  Output: how many arrows differ, and the vote histogram.

    python extras/consensus_study.py [repeats]
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from lfish.cpr import load_unique_sessions
from lfish.coupled import DEFAULT_MODES, learn_io_machine
from lfish.consensus import consensus_machine
from lfish.traces import build_traces

reps = int(sys.argv[1]) if len(sys.argv) > 1 else 40
T, _ = build_traces(load_unique_sessions(os.path.join(HERE, "..", ".."))[0])
J = [t for t in T if t.kind == "joint"]
for r, nm in (("F", "female"), ("M", "male")):
    full = learn_io_machine(J, r, mode=DEFAULT_MODES[r])
    cons, votes = consensus_machine(J, r, reps, holdout=0.10, mode=DEFAULT_MODES[r])
    fa, ca = full.triples, cons.triples
    hist = [sum(lo <= v < hi for v in votes.values()) for lo, hi in ((0, .25), (.25, .5), (.5, .75), (.75, .99), (.99, 1.01))]
    print(f"{nm}: full-data {len(fa)} arrows/{full.checks['states']} states; consensus {len(ca)} arrows/{cons.checks['states']} states; "
          f"only in full {len(fa - ca)}, only in consensus {len(ca - fa)}; checks ok={cons.checks['lstar_agrees'] and cons.checks['unfold_lossless']}")
    print(f"   votes: <25% {hist[0]}, 25-50% {hist[1]}, 50-75% {hist[2]}, 75-99% {hist[3]}, 100% {hist[4]}")
