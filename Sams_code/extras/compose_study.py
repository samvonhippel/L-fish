"""
compose_study.py - which composition of the female and male models is best?

Three candidate models, all learned with the SAME noise rule on the SAME training trials and all
scored teacher-forced on held-out courtship trials (events licensed / events):
  merged   one machine over the time-merged word; state = last event of EITHER animal
  async    female machine x male machine, independent (each animal's own ordering only; input ignored)
  coupled  each animal reacts to the partner's latest behaviour (I/O machines, lfish/coupled.py)

Controls (each is a word built from the same held-out events):
  order    events shuffled inside the trial  -> lift = real - shuffled   (does it capture ORDER?)
  retime   one animal's timestamps redrawn uniformly over the trial, its own sequence intact
           -> interaction = real - retimed   (does it capture the TIMING RELATION between animals?)
           the async model cannot change under retime by construction (negative control).

    python extras/compose_study.py
"""
import os, random, statistics, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lfish.cpr import load_unique_sessions
from lfish.coupled import Composition, learn_io_machine
from lfish.machines import project
from lfish.teachers import WindowTeacher
from lfish.traces import Trace, alphabet_of, build_traces, split_by_group

K, P = 2, 0.08   # own-order models; the reactive machines use lfish.coupled.DEFAULT_IO (10%)


class Pairs:
    """Window-2 allowed pairs, teacher-forced."""
    def __init__(self, traces):
        A = alphabet_of(traces)
        self.allowed = WindowTeacher(traces, A, window=2, min_support=K, min_prob=P, share="to").allowed
        self.starts = {b for _, b in self.allowed}
        self.n_arrows = len(self.allowed)

    def licensed(self, word):
        return [(i == 0 and w in self.starts) or (i > 0 and (word[i - 1], w) in self.allowed)
                for i, w in enumerate(word)]


class Merged:
    def __init__(self, traces): self.p = Pairs(traces); self.n_arrows = self.p.n_arrows
    def licensed(self, word): return self.p.licensed(list(word))


class Async:
    def __init__(self, traces):
        self.p = {r: Pairs(project(traces, r)) for r in "FM"}
        self.n_arrows = sum(p.n_arrows for p in self.p.values())
    def licensed(self, word):
        out = []
        for r in "FM":
            own = [w for w in word if w[0] == r]
            ok = iter(self.p[r].licensed(own))
            out.append({id_: next(ok) for id_, w in enumerate(word) if w[0] == r})
        merged = {**out[0], **out[1]}
        return [merged[i] for i in range(len(word))]


class Coupled:
    def __init__(self, traces):
        self.F, self.M = learn_io_machine(traces, "F"), learn_io_machine(traces, "M")
        self.c = Composition(self.F, self.M)
        self.n_arrows = len(self.F.triples) + len(self.M.triples)
    def licensed(self, word): return self.c.licensed(word)


def retime(t: Trace, rng):
    role = rng.choice("FM")
    t0, t1 = min(t.times), max(t.times)
    ev = [(tm, s) for tm, s in zip(t.times, t.symbols) if s[0] != role]
    mine = [s for s in t.symbols if s[0] == role]
    ev += [(x, s) for x, s in zip(sorted(rng.uniform(t0, t1) for _ in mine), mine)]
    ev.sort(key=lambda e: (e[0], e[1]))
    return tuple(s for _, s in ev)


def cov(model, words):
    ok = n = 0
    for w in words:
        l = model.licensed(list(w)); ok += sum(l); n += len(l)
    return ok / n


import math
from collections import Counter
from lfish.coupled import io_events


def info_gain(train, test_words, role, lam=5.0):
    """Held-out bits per event gained by knowing the partner's latest behaviour:
    log-loss of P(b | own last a)  minus  log-loss of P(b | a, partner latest i)  (smoothed, backoff).
    > 0 means the partner's behaviour predicts the animal's next behaviour beyond its own history."""
    cab, ca, cabi, cai = Counter(), Counter(), Counter(), Counter()
    A = set()
    for t in train:
        for a, i, b in io_events(t, role):
            cab[(a, b)] += 1; ca[a] += 1; cabi[(a, i, b)] += 1; cai[(a, i)] += 1; A.add(b)
    V = len(A)
    def p_a(a, b): return (cab[(a, b)] + 0.5) / (ca[a] + 0.5 * V)
    def p_ai(a, i, b): return (cabi[(a, i, b)] + lam * p_a(a, b)) / (cai[(a, i)] + lam)
    la = lai = n = 0
    for w in test_words:
        for a, i, b in io_events(Trace("x", "x", "joint", tuple(w), tuple(range(len(w)))), role):
            if b not in A: continue
            la -= math.log2(p_a(a, b)); lai -= math.log2(p_ai(a, i, b)); n += 1
    return (la - lai) / n if n else 0.0


def main():
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
    S, _ = load_unique_sessions(root)
    T, _ = build_traces(S)
    J = [t for t in T if t.kind == "joint"]
    res = {n: [] for n in ("merged", "async", "coupled")}
    for seed in range(6):
        tr, te = split_by_group(J, 0.25, seed)
        rng = random.Random(seed)
        real = [t.symbols for t in te]
        shuf = [tuple(rng.sample(t.symbols, len(t.symbols))) for t in te for _ in range(3)]
        rt = [retime(t, rng) for t in te for _ in range(3)]
        for name, cls in (("merged", Merged), ("async", Async), ("coupled", Coupled)):
            m = cls(tr)
            c, s, r = cov(m, real), cov(m, shuf), cov(m, rt)
            res[name].append((c, s, r, m.n_arrows))
    gains = {r: [] for r in ("F", "M")}
    for seed in range(6):
        tr, te = split_by_group(J, 0.25, seed); rng = random.Random(100 + seed)
        for r in gains:
            g_real = info_gain(tr, [t.symbols for t in te], r)
            g_ctrl = statistics.mean(info_gain(tr, [retime(t, rng) for t in te], r) for _ in range(5))
            gains[r].append((g_real, g_ctrl))
    print(f"{'model':<9}{'coverage':>9}{'shuffled':>9}{'order lift':>11}{'retimed':>9}{'interaction':>12}{'arrows':>8}")
    for name, r in res.items():
        c, s, rt, a = (statistics.mean(x[i] for x in r) for i in range(4))
        print(f"{name:<9}{c:9.3f}{s:9.3f}{c - s:11.3f}{rt:9.3f}{c - rt:12.3f}{a:8.0f}")
    print("\nInformation gain from the partner's latest behaviour (bits per event, held-out):")
    for r, v in gains.items():
        print(f"  {'female' if r == 'F' else 'male  '} reacting: real {statistics.mean(x[0] for x in v):+.4f}   "
              f"partner retimed (control) {statistics.mean(x[1] for x in v):+.4f}   "
              f"splits with real > control: {sum(x[0] > x[1] for x in v)}/6")


if __name__ == "__main__":
    main()
