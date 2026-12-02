"""
ongoing_study.py - does using the partner's IN-PROGRESS behaviour (and idle gaps) beat the partner's latest-started behaviour?

Compares reactive machines with input = "latest" and input = "ongoing" at the same 5% cutoff on held-out trials:
coverage, lift over shuffled symbols (same time slots), and held-out information gain with a shuffled-partner control
(the partner inputs of each held-out trace are replaced by those of another held-out trace).

    python extras/ongoing_study.py
"""
import math, os, random, statistics, sys
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lfish.cpr import load_unique_sessions
from lfish.coupled import Composition, DEFAULT_IO, io_events, learn_io_machine
from lfish.traces import Trace, build_traces, split_by_group


def permuted(t, rng):
    s = list(t.symbols); rng.shuffle(s)
    return Trace(t.id, t.group, t.kind, tuple(s), t.times, t.source_files, t.ends)


def gain(train, test, role, mode, control, rng, lam=5.0):
    cab, ca, cabi, cai, A = Counter(), Counter(), Counter(), Counter(), set()
    for t in train:
        for a, i, b in io_events(t, role, mode):
            cab[(a, b)] += 1; ca[a] += 1; cabi[(a, i, b)] += 1; cai[(a, i)] += 1; A.add(b)
    V = len(A)
    pa = lambda a, b: (cab[(a, b)] + .5) / (ca[a] + .5 * V)
    pai = lambda a, i, b: (cabi[(a, i, b)] + lam * pa(a, b)) / (cai[(a, i)] + lam)
    evs = [list(io_events(t, role, mode)) for t in test]
    if control:                                   # swap partner inputs between held-out trials
        inputs = [[i for _, i, _ in e] for e in evs]
        rng.shuffle(inputs)
        evs = [[(a, inputs[k][n % len(inputs[k])] if inputs[k] else i, b) for n, (a, i, b) in enumerate(e)]
               for k, e in enumerate(evs)]
    d = n = 0
    for e in evs:
        for a, i, b in e:
            if b in A:
                d += math.log2(pai(a, i, b)) - math.log2(pa(a, b)); n += 1
    return d / n


def main():
    S, _ = load_unique_sessions(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
    T, _ = build_traces(S)
    J = [t for t in T if t.kind == "joint"]
    rows = {m: [] for m in ("latest", "ongoing")}
    for seed in range(6):
        tr, te = split_by_group(J, 0.25, seed); rng = random.Random(seed)
        for mode in rows:
            F, M = learn_io_machine(tr, "F", DEFAULT_IO, mode=mode), learn_io_machine(tr, "M", DEFAULT_IO, mode=mode)
            C = Composition(F, M)
            cov = lambda ts: sum(sum(C.licensed_trace(t)) for t in ts) / sum(len(t) for t in ts)
            real = cov(te); shuf = statistics.mean(cov([permuted(t, rng) for t in te]) for _ in range(3))
            g = {r: (gain(tr, te, r, mode, False, rng), statistics.mean(gain(tr, te, r, mode, True, rng) for _ in range(5))) for r in "FM"}
            rows[mode].append((real, real - shuf, len(F.triples) + len(M.triples), g["F"], g["M"]))
    print(f"{'input':<9}{'coverage':>9}{'order lift':>11}{'arrows':>8}   female gain real/control   male gain real/control")
    for mode, r in rows.items():
        m = lambda i: statistics.mean(x[i] for x in r)
        gf = [statistics.mean(x[3][k] for x in r) for k in (0, 1)]; gm = [statistics.mean(x[4][k] for x in r) for k in (0, 1)]
        print(f"{mode:<9}{m(0):9.3f}{m(1):11.3f}{m(2):8.0f}   {gf[0]:+.4f} / {gf[1]:+.4f}        {gm[0]:+.4f} / {gm[1]:+.4f}")


if __name__ == "__main__":
    main()
