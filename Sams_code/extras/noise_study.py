"""
noise_study.py - which noise-reduction rule is best for behavioural automata?

Part 1 (ground truth, synthetic): a known machine with one RARE behaviour is corrupted at
increasing noise; each rule is scored on how well its allowed (last, next) pairs match the true
ones (precision / recall / F1) and on whether it keeps the rare behaviour's real transitions.
Part 2 (real data): held-out lift and size of each rule on the real recordings.

    python noise_study.py
"""
import csv, os, random, statistics, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from extras.synthetic import corrupt, random_behaviour_machine, sample_traces
from lfish.teachers import WindowTeacher
from lfish.lstar import LStar
from extras.evaluate import score
from lfish.cpr import load_unique_sessions
from lfish.traces import build_traces, alphabet_of, split_by_group

COMMON = tuple(f"b{i}" for i in range(8)); RARE = "r"; ALPHA = COMMON + (RARE,)
RULES = {
    "none (keep everything)":      dict(min_support=1, min_prob=0.0),
    "k>=2 only":                   dict(min_support=2, min_prob=0.0),
    "ratio p=.05 (old)":           dict(min_support=2, min_prob=0.05),
    "ratio p=.05 + rare (current)": dict(min_support=2, min_prob=0.05, rare_enrich=2.0),
    "ratio p=.10 + rare":          dict(min_support=2, min_prob=0.10, rare_enrich=2.0),
    "TO-share p=.02":              dict(min_support=2, min_prob=0.02, share="to"),
    "TO-share p=.05":              dict(min_support=2, min_prob=0.05, share="to"),
    "TO-share p=.10":              dict(min_support=2, min_prob=0.10, share="to"),
    "TO-share p=.20":              dict(min_support=2, min_prob=0.20, share="to"),
    "TO .10 (current)":            dict(min_support=2, min_prob=0.10, share="to"),
    "TO floor .02 + lift>=1.5":    dict(min_support=2, min_prob=0.02, share="to", min_lift=1.5),
    "TO floor .02 + lift>=2":      dict(min_support=2, min_prob=0.02, share="to", min_lift=2.0),
    "TO floor .05 + lift>=1.5":    dict(min_support=2, min_prob=0.05, share="to", min_lift=1.5),
    "TO floor .05 + lift>=2":      dict(min_support=2, min_prob=0.05, share="to", min_lift=2.0),
    "TO floor .00 + lift>=2":      dict(min_support=2, min_prob=0.0, share="to", min_lift=2.0),
    "wilson p=.05":                dict(min_support=2, min_prob=0.05, method="wilson"),
    "wilson p=.03":                dict(min_support=2, min_prob=0.03, method="wilson"),
    "binom eps=.3":                dict(min_support=2, method="binom", eps=0.3),
    "binom eps=.5":                dict(min_support=2, method="binom", eps=0.5),
    "binom eps=.5 + floor .02 (NEW)": dict(min_support=2, method="binom", eps=0.5, min_prob=0.02),
    "binom eps=.5 + floor .05":    dict(min_support=2, method="binom", eps=0.5, min_prob=0.05),
}


def machine(seed):
    m = random_behaviour_machine(5, COMMON, branching=2, seed=seed)
    # one state also emits the rare behaviour (2% of the time) and carries on as usual
    q = 0; edges = m[q]; keep = 0.97
    m[q] = [(a, r, p * keep) for a, r, p in edges] + [(RARE, edges[0][1], 0.03)]
    return m


def true_pairs(m):
    pairs = set()
    for q, edges in m.items():
        for a, r, p in edges:
            for b, _, _ in m[r]:
                pairs.add((a, b))
    return pairs


def prf(found, truth):
    tp = len(found & truth)
    pr = tp / len(found) if found else 0.0
    rc = tp / len(truth) if truth else 0.0
    return pr, rc, (2 * pr * rc / (pr + rc) if pr + rc else 0.0)


def part1():
    rows = []
    for noise in (0.0, 0.1, 0.2, 0.3, 0.4):
        for name, kw in RULES.items():
            res = []
            for sd in range(6):
                m = machine(sd)
                clean = sample_traces(m, 60, 200, seed=sd)
                tr = corrupt(clean, ALPHA, noise * .5, noise * .25, noise * .25, seed=sd)
                t = WindowTeacher(tr, ALPHA, window=2, seed=sd, **kw)
                found, truth = set(t.allowed), true_pairs(m)
                pr, rc, f1 = prf(found, truth)
                rare_t = {p for p in truth if RARE in p}; rare_f = {p for p in found if RARE in p}
                res.append((pr, rc, f1, len(rare_t & rare_f) / len(rare_t) if rare_t else 1.0))
            rows.append({"noise": noise, "rule": name, **{k: round(statistics.mean(r[i] for r in res), 3)
                         for i, k in enumerate(("precision", "recall", "f1", "rare_recall"))}})
    return rows


def part2(root):
    S, _ = load_unique_sessions(root); T, _ = build_traces(S)
    A = alphabet_of(T); rows = []
    for name, kw in RULES.items():
        res = []
        for seed in range(4):
            tr, te = split_by_group(T, 0.25, seed)
            teacher = WindowTeacher(tr, A, window=2, seed=seed, **kw)
            d = LStar(A, teacher, ce_mode="rs").run()
            res.append(score(d, te, seed=seed))
        rows.append({"rule": name, **{k: round(statistics.mean(r[k] for r in res), 4) for k in ("states", "coverage", "shuffled", "lift")}})
    return rows


if __name__ == "__main__":
    OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"); os.makedirs(OUT, exist_ok=True)
    r1 = part1()
    with open(os.path.join(OUT, "noise_study_synthetic.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(r1[0])); w.writeheader(); w.writerows(r1)
    for noise in (0.0, 0.2, 0.4):
        print(f"\nnoise {noise}")
        for r in r1:
            if r["noise"] == noise:
                print(f"  {r['rule']:<30} P={r['precision']:.2f} R={r['recall']:.2f} F1={r['f1']:.2f} rare_recall={r['rare_recall']:.2f}")
    r2 = part2(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
    with open(os.path.join(OUT, "noise_study_real.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(r2[0])); w.writeheader(); w.writerows(r2)
    print("\nreal data (held-out):")
    for r in r2:
        print(f"  {r['rule']:<30} states={r['states']:<6} cov={r['coverage']:.3f} shuffled={r['shuffled']:.3f} lift={r['lift']:.4f}")
