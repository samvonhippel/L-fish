"""
sample_run.py - (1) event-by-event samples of the learned automaton explaining held-out
recordings, split by animal; (2) sensitivity of the result to the preprocessing assumptions
(bounce merge, repeat collapse, female-clock lag).

    python extras/sample_run.py
"""
import argparse, csv, json, os, random, statistics, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lfish.cpr import load_unique_sessions
from extras.evaluate import score
from lfish.lstar import LStar
from lfish.teachers import WindowTeacher
from lfish.traces import alphabet_of, build_traces, split_by_group


def explain(dfa, seq):
    """Optimal explanation: returns list of (symbol, state_before or None if skipped)."""
    t = dfa.trimmed(); n = t.n_states; INF = len(seq) + 1
    cost = [[0] * n]; back = []
    for a in seq:
        cur = cost[-1]; nxt = [INF] * n; bk = [None] * n
        best = min(range(n), key=lambda q: cur[q])
        for q in range(n):
            r = t.delta.get((q, a))
            if r is not None and cur[q] < nxt[r]:
                nxt[r] = cur[q]; bk[r] = (q, True)
        for q in range(n):
            if cur[best] + 1 < nxt[q]:
                nxt[q] = cur[best] + 1; bk[q] = (best, False)
        cost.append(nxt); back.append(bk)
    q = min(range(n), key=lambda x: cost[-1][x]); out = []
    for i in range(len(seq) - 1, -1, -1):
        p, ok = back[i][q]
        out.append((seq[i], p if ok else None)); q = p
    return out[::-1]


def fit(tr, A, w=2, p=0.02, seed=0):
    return LStar(A, WindowTeacher(tr, A, window=w, min_support=3, min_prob=p, seed=seed), ce_mode="rs").run().minimized()


def role_cov(dfa, te):
    tot = {"F": [0, 0], "M": [0, 0]}
    for t in te:
        ex = explain(dfa, list(t.symbols))
        for s, st in ex:
            r = s[0]; tot[r][1] += 1; tot[r][0] += st is not None
    return {r: round(a / b, 3) if b else None for r, (a, b) in tot.items()}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")); ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"))
    a = ap.parse_args()
    sessions, _ = load_unique_sessions(a.root)
    traces, _ = build_traces(sessions)
    joint = [t for t in traces if t.kind == "joint"]; A = alphabet_of(joint)
    tr, te = split_by_group(joint, 0.25, 0)
    dfa = fit(tr, A)
    lines = [f"Joint automaton: {dfa.n_states} states, trained on {len(tr)} traces, tested on {len(te)} held-out", ""]
    lines.append(f"Coverage by animal on held-out data: {role_cov(dfa, te)}")
    rng = random.Random(1)
    for t in rng.sample(te, min(3, len(te))):
        ex = explain(dfa, list(t.symbols))[:40]
        k = sum(s is not None for _, s in ex)
        lines.append(f"\n{t.id}: first {len(ex)} events, {k} explained")
        lines.append("  " + " ".join(s if st is not None else f"[{s}]" for s, st in ex))
    lines.append("\n[brackets] = event the automaton could not explain (skipped)")
    open(os.path.join(a.out, "samples.txt"), "w").write("\n".join(lines)); print("\n".join(lines))

    rows = []
    settings = [("baseline", {}), ("merge_gap=0.5s", {"merge_gap_s": .5}), ("merge_gap=1s", {"merge_gap_s": 1.0}),
                ("collapse_repeats", {"collapse_repeats": True}),
                ("lag=+1s", {"lag_s": 1.0}), ("lag=+3s", {"lag_s": 3.0}), ("lag=-3s", {"lag_s": -3.0}), ("lag=+10s", {"lag_s": 10.0})]
    for name, kw in settings:
        trs, _ = build_traces(sessions, **kw)
        jt = [t for t in trs if t.kind == "joint"]; AA = alphabet_of(jt); res = []
        for seed in range(4):
            r_tr, r_te = split_by_group(jt, 0.25, seed)
            res.append(score(fit(r_tr, AA, seed=seed), r_te, seed=seed))
        m = lambda k: round(statistics.mean(x[k] for x in res), 4)
        rows.append({"setting": name, "events": sum(len(t) for t in jt), "states": m("states"), "coverage": m("coverage"), "lift": m("lift")})
        print(rows[-1], flush=True)
    with open(os.path.join(a.out, "sensitivity.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

if __name__ == "__main__":
    main()
