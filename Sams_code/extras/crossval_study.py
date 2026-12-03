"""
crossval_study.py - does the result change under repeated 5% hold-out cross-validation?

Procedure (repeated random sub-sampling, 5% of TRIALS held out each time):
  1. split the courtship trials BY TRIAL (so one female/trial never sits on both sides);
  2. learn female + male reactive machines (and the independent / merged baselines) on the other 95%;
  3. score each held-out event: is it licensed by the model?  (teacher-forced, pooled over repeats)
  4. control: the same held-out events with their order shuffled (onset times kept), so
     lift = real coverage - shuffled coverage measures what the model really captured.
  5. stability: how often each arrow learned on the full data is re-learned on a 95% sample.

    python extras/crossval_study.py [repeats]
"""
import os, random, statistics, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lfish.cpr import load_unique_sessions
from lfish.coupled import Composition, learn_io_machine, DEFAULT_MODES
from lfish.traces import Trace, build_traces, split_by_group
from compose_study import Merged, Async, Pairs  # noqa: E402  (same noise rule K=2, P=5%)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def shuffled(t: Trace, rng) -> Trace:
    """Same onset times, events (symbol + duration) permuted among them."""
    ev = [(s, e - tm) for s, tm, e in zip(t.symbols, t.times, t.ends)]
    rng.shuffle(ev)
    return Trace(t.id, t.group, t.kind, tuple(s for s, _ in ev), t.times, t.source_files,
                 tuple(tm + d for (_, d), tm in zip(ev, t.times)))


def main():
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    S, _ = load_unique_sessions(os.path.join(HERE, "..", ".."))
    T, _ = build_traces(S)
    J = [t for t in T if t.kind == "joint"]
    groups = {t.group for t in J}
    print(f"{len(J)} joint traces in {len(groups)} trials; hold out 5% of trials ({max(1, round(.05 * len(groups)))}) x {reps} repeats")

    full = {r: learn_io_machine(J, r, mode=DEFAULT_MODES[r]) for r in "FM"}
    full_arrows = {r: full[r].triples for r in "FM"}
    kept = {r: {x: 0 for x in full_arrows[r]} for r in "FM"}
    tot = {n: [0, 0, 0] for n in ("merged", "async", "coupled")}   # ok_real, ok_shuf, n
    per_rep = {n: [] for n in tot}
    for seed in range(reps):
        tr, te = split_by_group(J, 0.05, seed)
        rng = random.Random(seed)
        te_sh = [shuffled(t, rng) for t in te for _ in range(3)]
        F, M = (learn_io_machine(tr, r, seed=seed, mode=DEFAULT_MODES[r]) for r in "FM")
        for r, mach in (("F", F), ("M", M)):
            for x in full_arrows[r]:
                kept[r][x] += x in mach.triples
        comp = Composition(F, M)
        models = {"merged": Merged(tr), "async": Async(tr)}
        n_ev = sum(len(t) for t in te)
        def cov(lic_fn, ts):
            ok = n = 0
            for t in ts:
                l = lic_fn(t); ok += sum(l); n += len(l)
            return ok, n
        for name in tot:
            f = comp.licensed_trace if name == "coupled" else (lambda t, m=models[name]: m.licensed(list(t.symbols)))
            a, n = cov(f, te); b, m = cov(f, te_sh)
            tot[name][0] += a; tot[name][1] += b; tot[name][2] += n
            per_rep[name].append(a / n - b / m)
    print(f"\n{'model':<9}{'held-out coverage':>18}{'shuffled':>10}{'lift':>8}{'lift sd over repeats':>22}")
    for name, (a, b, n) in tot.items():
        print(f"{name:<9}{a / n:18.3f}{b / (3 * n):10.3f}{a / n - b / (3 * n):8.3f}{statistics.pstdev(per_rep[name]):22.3f}")
    print("\nArrow stability (share of 95% subsamples that re-learn each arrow of the full-data machine):")
    for r, nm in (("F", "female"), ("M", "male")):
        v = sorted(kept[r].values())
        share = [x / reps for x in v]
        print(f"  {nm}: {len(v)} arrows; always re-learned {sum(s == 1 for s in share)}, "
              f">=90% {sum(s >= .9 for s in share)}, <50% {sum(s < .5 for s in share)}; median {statistics.median(share):.2f}")


if __name__ == "__main__":
    main()
