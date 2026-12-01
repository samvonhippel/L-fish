"""
benchmark_synthetic.py - do the learners work when we KNOW the answer?

Invents a stochastic behaviour machine with a known number of states, generates recordings
of roughly the size of the real corpus, corrupts them at increasing noise levels (the real
replicate codings disagree on 31-50% of events), and reports for each method how much real
behavioural order its automaton captures on clean held-out data (lift) and how big it is.

    python extras/benchmark_synthetic.py     # prints a table, writes extras/results/synthetic_benchmark.csv
"""
import csv
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from extras.alergia import Alergia
from extras.evaluate import score
from lfish.lstar import LStar
from extras.synthetic import corrupt, random_behaviour_machine, sample_traces, true_dfa
from lfish.teachers import WindowTeacher

ALPHABET = tuple(f"b{i}" for i in range(8))
TRUE_STATES = 5
NOISE_LEVELS = (0.0, 0.1, 0.2, 0.3, 0.4)        # total fraction of events corrupted
CONFIGS = [("lstar", dict(window=2, min_prob=p)) for p in (0.0, 0.05, 0.1, 0.2)] + \
          [("lstar", dict(window=3, min_prob=p)) for p in (0.0, 0.05, 0.1, 0.2)] + \
          [("alergia", dict(alpha=a, min_edge_prob=p)) for a in (0.1, 0.3, 0.5) for p in (0.0, 0.05)]


def run_once(machine_seed, noise, cfg):
    machine = random_behaviour_machine(TRUE_STATES, ALPHABET, branching=2, seed=machine_seed)
    clean = sample_traces(machine, 60, 200, seed=machine_seed)
    test = sample_traces(machine, 20, 200, seed=machine_seed + 1000)          # clean held-out data
    train = corrupt(clean, ALPHABET, sub=noise * 0.5, dele=noise * 0.25, ins=noise * 0.25, seed=machine_seed)
    method, p = cfg
    if method == "lstar":
        teacher = WindowTeacher(train, ALPHABET, window=p["window"], min_support=3, min_prob=p["min_prob"], seed=machine_seed)
        dfa = LStar(ALPHABET, teacher, ce_mode="rs").run()
    else:
        dfa = Alergia(ALPHABET, alpha=p["alpha"], min_edge_prob=p["min_edge_prob"]).fit([t.symbols for t in train]).to_dfa()
    return score(dfa, test, seed=machine_seed)


def main():
    rows = []
    for noise in NOISE_LEVELS:
        for cfg in CONFIGS:
            res = [run_once(s, noise, cfg) for s in range(5)]
            rows.append({"noise": noise, "method": cfg[0], "config": ",".join(f"{k}={v}" for k, v in cfg[1].items()),
                         "states": statistics.mean(r["states"] for r in res),
                         "coverage": statistics.mean(r["coverage"] for r in res),
                         "lift": statistics.mean(r["lift"] for r in res)})
    OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"); os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "synthetic_benchmark.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"truth: {TRUE_STATES}-state machine over {len(ALPHABET)} behaviours (+1 start-up state for 'every state is initial')")
    print(f"{'noise':>5}  {'best L* (states, lift)':>34}  {'best Alergia (states, lift)':>36}")
    for noise in NOISE_LEVELS:
        out = []
        for m in ("lstar", "alergia"):
            r = max((x for x in rows if x["noise"] == noise and x["method"] == m), key=lambda x: x["lift"])
            out.append(f"{r['config']:<26} {r['states']:>5.1f} {r['lift']:.3f}")
        print(f"{noise:>5.1f}  {out[0]:>34}  {out[1]:>36}")


if __name__ == "__main__":
    main()
