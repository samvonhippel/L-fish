"""
compare_study.py - independent composition vs learned combined machine (= how much interaction).

Learn female, male and combined machines on training trials; build the asynchronous product of
the female and male machines (the two animals acting independently); score both on held-out
joint traces.  The gap in lift is behaviour that only the combined machine explains.

    python compare_study.py
"""
import os, statistics, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lfish.cpr import load_unique_sessions
from extras.evaluate import score
from lfish.machines import async_product, build_three
from lfish.traces import build_traces, split_by_group

S, _ = load_unique_sessions(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
T, _ = build_traces(S)
joint = [t for t in T if t.kind == "joint"]
rows = {"combined (learned, interaction)": [], "female x male, independent (async product)": []}
for seed in range(6):
    tr_all, _ = split_by_group(T, 0.25, seed)
    _, te = split_by_group(joint, 0.25, seed)
    keep = {t.group for t in te}
    tr_all = [t for t in tr_all if t.group not in keep]            # no trial in both train and test
    th = build_three(tr_all)
    prod = async_product(th["female"]["dfa"], th["male"]["dfa"])
    for name, dfa in (("combined (learned, interaction)", th["combined"]["dfa"]),
                      ("female x male, independent (async product)", prod)):
        sc = score(dfa, te, seed=seed)
        rows[name].append((sc["coverage"], sc["shuffled"], sc["lift"], sc["states"]))
print(f"{'model':<46}{'coverage':>9}{'shuffled':>9}{'lift':>7}{'states':>8}")
for name, r in rows.items():
    m = [statistics.mean(x[i] for x in r) for i in range(4)]
    print(f"{name:<46}{m[0]:9.3f}{m[1]:9.3f}{m[2]:7.3f}{m[3]:8.1f}")
