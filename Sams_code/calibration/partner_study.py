"""
partner_study.py - does knowing the partner's behaviour help predict an animal's next behaviour?

Run from the Sams_code folder:   PYTHONPATH=. python calibration/partner_study.py
Courtship trials only (the 60 joint traces).  Same protocol as cutoff_study.py: 10 folds x 3 shuffles, folds by trial,
arrows kept if seen in >= 2 independent training recordings, 2% uniform leak.  Score = held-out nats per event.
  baseline   P(next | own last behaviour)                                  (the plain machine)
  reactive   P(next | own last behaviour, partner input)                   (the reactive machine; the female reads the
                                                                           male's latest behaviour, the male the female's
                                                                           behaviour still in progress, or idle)
"""
import math, os, random
from collections import Counter, defaultdict
from lfish.coupled import DEFAULT_MODES, io_events
from lfish.cpr import load_unique_sessions
from lfish.traces import build_traces

EPS = 0.02
sessions, _ = load_unique_sessions(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
traces, _ = build_traces(sessions, collapse_repeats=True)
joint = [t for t in traces if t.kind == "joint"]


def model(train, role, use_partner):
    c, sup = Counter(), defaultdict(set)
    for t in train:
        for a, i, b in io_events(t, role, DEFAULT_MODES[role]):
            k = (a, i if use_partner else None, b)
            c[k] += 1; sup[k].add(t.group)
    keep = {k: n for k, n in c.items() if len(sup[k]) >= 2}
    out = Counter()
    for (a, i, b), n in keep.items():
        out[(a, i)] += n
    return keep, out


def score(test, role, keep, out, use_partner, alph):
    u = 1 / len(alph); ll = N = 0
    for t in test:
        for a, i, b in io_events(t, role, DEFAULT_MODES[role]):
            ctx = (a, i if use_partner else None)
            p = (1 - EPS) * (keep.get((a, ctx[1], b), 0) / out[ctx] if out[ctx] else u) + EPS * u
            ll -= math.log(p); N += 1
    return ll, N


for role, name in (("F", "female"), ("M", "male")):
    alph = sorted({x for t in joint for x in t.symbols if x[0] == role})
    groups = sorted({t.group for t in joint})
    res = {False: [0.0, 0], True: [0.0, 0]}
    for rep in range(3):
        random.Random(rep).shuffle(groups)
        for f in range(10):
            test_g = set(groups[f::10])
            train = [t for t in joint if t.group not in test_g]; test = [t for t in joint if t.group in test_g]
            for use in (False, True):
                keep, out = model(train, role, use)
                a, n = score(test, role, keep, out, use, alph)
                res[use][0] += a; res[use][1] += n
    b, r = res[False][0] / res[False][1], res[True][0] / res[True][1]
    print(f"{name}: baseline {b:.4f}  reactive {r:.4f}  difference {b - r:+.4f} nats per event ({res[False][1] // 30} held-out events per repeat)")
