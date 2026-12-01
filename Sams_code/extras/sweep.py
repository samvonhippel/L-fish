"""
run.py - the end-to-end experiment:  CPR files -> traces -> learners -> held-out scores.

    python -m extras.sweep --root .. --out results            # full experiment
    python -m extras.sweep --root .. --out results --quick    # small grid, 2 splits (a minute)

For each corpus (joint = female+male, solo = male alone) and each of several random
group-wise train/test splits, every learner/parameter setting is trained on the training
traces and scored on the held-out traces with evaluate.score.  Results are averaged over
splits.  The "recommended" automaton is the smallest one whose mean lift is within 10% of
the best mean lift; it is then re-learned on ALL the data and written out as .dot/.json/.txt.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List

from extras.alergia import Alergia
from lfish.cpr import load_unique_sessions
from extras.evaluate import score
from lfish.lstar import LStar
from extras.noise import replicate_noise
from lfish.teachers import WindowTeacher, window_dfa
from lfish.traces import alphabet_of, build_traces, split_by_group

GRID_FULL = {
    "lstar": {"window": (2, 3), "min_prob": (0.0, 0.02, 0.05, 0.1, 0.15, 0.2), "min_support": (3,), "rare_enrich": (0.0, 2.0)},
    "alergia": {"alpha": (0.1, 0.2, 0.3, 0.5), "min_edge_prob": (0.0, 0.05, 0.1)},
}
GRID_QUICK = {
    "lstar": {"window": (2, 3), "min_prob": (0.0, 0.05, 0.1), "min_support": (3,), "rare_enrich": (0.0, 2.0)},
    "alergia": {"alpha": (0.2, 0.5), "min_edge_prob": (0.0, 0.05)},
}


DEFAULT_TEACHER = dict(window=2, min_support=2, min_prob=0.08, method="ratio", share="to", rare_enrich=0.0)   # see README


def _label(m: str, p: dict) -> str:
    return m + "(" + ",".join(f"{k}={v}" for k, v in p.items()) + ")"


def run_split(args) -> List[dict]:
    corpus, seed, traces, grid, test_fraction = args
    tr, te = split_by_group(traces, test_fraction, seed)
    A = alphabet_of(traces)
    rows = []
    for w in grid["lstar"]["window"]:
        for k in grid["lstar"]["min_support"]:
            for p, re_ in [(p, r) for p in grid["lstar"]["min_prob"] for r in grid["lstar"]["rare_enrich"]]:
                t0 = time.time()
                teacher = WindowTeacher(tr, A, window=w, min_support=k, min_prob=p, rare_enrich=re_, seed=seed)
                L = LStar(A, teacher, ce_mode="rs")
                dfa = L.run()
                sc = score(dfa, te, seed=seed)
                params = {"window": w, "min_prob": p, "min_support": k, "rare_enrich": re_}
                rows.append({"corpus": corpus, "seed": seed, "method": "lstar", "config": _label("lstar", params),
                             **{f"p_{a}": b for a, b in params.items()}, **sc,
                             "membership_queries": L.n_membership, "equivalence_queries": L.n_equivalence,
                             "seconds": round(time.time() - t0, 2)})
    for al in grid["alergia"]["alpha"]:
        t0 = time.time()
        model = Alergia(A, alpha=al).fit([t.symbols for t in tr])
        fit_s = time.time() - t0
        for p in grid["alergia"]["min_edge_prob"]:
            model.min_edge_prob = p
            dfa = model.to_dfa()
            sc = score(dfa, te, seed=seed)
            params = {"alpha": al, "min_edge_prob": p}
            rows.append({"corpus": corpus, "seed": seed, "method": "alergia", "config": _label("alergia", params),
                         **{f"p_{a}": b for a, b in params.items()}, **sc,
                         "membership_queries": 0, "equivalence_queries": 0, "seconds": round(fit_s, 2)})
    return rows


def aggregate(rows: List[dict]) -> List[dict]:
    g = defaultdict(list)
    for r in rows:
        g[(r["corpus"], r["config"])].append(r)
    out = []
    for (corpus, config), rs in g.items():
        def ms(key):
            v = [r[key] for r in rs]
            return statistics.mean(v), (statistics.stdev(v) if len(v) > 1 else 0.0)
        s, ssd = ms("states"); c, _ = ms("coverage"); sh, _ = ms("shuffled"); l, lsd = ms("lift")
        out.append({"corpus": corpus, "config": config, "method": rs[0]["method"], "n_splits": len(rs),
                    "states_mean": round(s, 1), "states_sd": round(ssd, 1), "coverage": round(c, 4),
                    "shuffled": round(sh, 4), "lift_mean": round(l, 4), "lift_sd": round(lsd, 4)})
    return out


def pick_parsimonious(agg: List[dict], corpus: str, method: str = None, tol: float = 0.15) -> dict:
    """Smallest model whose mean lift is within `tol` (relative) of the best mean lift.
    The tolerance is a judgement call: on the joint corpus 10% selects a 107-state model and
    15% a 12-state one, for a lift difference of about 0.01 (see results_summary.csv)."""
    cand = [a for a in agg if a["corpus"] == corpus and (method is None or a["method"] == method)]
    best = max(a["lift_mean"] for a in cand)
    ok = [a for a in cand if a["lift_mean"] >= (1 - tol) * best]
    return min(ok, key=lambda a: (a["states_mean"], -a["lift_mean"]))


def learn_final(config_row: dict, traces, seed: int = 0):
    A = alphabet_of(traces)
    cfg = config_row["config"]
    params = dict(kv.split("=") for kv in cfg[cfg.index("(") + 1:-1].split(","))
    if config_row["method"] == "lstar":
        teacher = WindowTeacher(traces, A, window=int(params["window"]), min_support=int(params["min_support"]),
                                min_prob=float(params["min_prob"]), rare_enrich=float(params.get("rare_enrich", 0)), seed=seed)
        return LStar(A, teacher, ce_mode="rs").run()
    m = Alergia(A, alpha=float(params["alpha"]), min_edge_prob=float(params["min_edge_prob"]))
    return m.fit([t.symbols for t in traces]).to_dfa()


def plot_pareto(agg: List[dict], path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ncorp = len({a["corpus"] for a in agg})
    fig, axes = plt.subplots(1, ncorp, figsize=(6 * ncorp, 4.6), squeeze=False)
    axes = axes[0]
    colors = {"lstar": "#1f6fb2", "alergia": "#d1603d"}
    for ax, corpus in zip(axes, sorted({a["corpus"] for a in agg})):
        for method in ("lstar", "alergia"):
            pts = [a for a in agg if a["corpus"] == corpus and a["method"] == method]
            ax.errorbar([a["states_mean"] for a in pts], [a["lift_mean"] for a in pts],
                        yerr=[a["lift_sd"] for a in pts], fmt="o", ms=5, color=colors[method],
                        alpha=.8, capsize=2, label={"lstar": "L* (corpus teacher)", "alergia": "Alergia"}[method])
        ax.set_xscale("log")
        ax.set_xlabel("states after minimisation (log scale)")
        ax.set_ylabel("lift on held-out traces  (coverage - shuffled coverage)")
        ax.set_title({"joint": "Courtship: female + male", "solo": "Male alone", "all": "All recordings: female + male"}[corpus])
        ax.axhline(0, color="k", lw=.6)
        ax.grid(alpha=.25)
        ax.legend(frameon=False)
    fig.suptitle("Smaller and higher is better: how much real behavioural order each automaton captures")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."), help="folder containing the .CPR files (searched recursively)")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_sweep"))
    ap.add_argument("--seeds", type=int, default=6, help="number of random group-wise train/test splits")
    ap.add_argument("--test-fraction", type=float, default=0.25)
    ap.add_argument("--min-file-share", type=float, default=0.0, help="drop keys in fewer than this share of files (0 = keep every behaviour)")
    ap.add_argument("--merge-gap", type=float, default=0.0, help="merge same-key re-presses closer than this many seconds")
    ap.add_argument("--collapse-repeats", action="store_true", help="collapse runs of the same behaviour")
    ap.add_argument("--separate", action="store_true", help="old behaviour: separate male+female and male-alone automata")
    ap.add_argument("--final-only", action="store_true", help="skip the parameter sweep; learn the default automaton directly (seconds)")
    ap.add_argument("--interaction", action="store_true", help="also draw the cross-animal interaction view (off by default)")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--tol", type=float, default=0.15, help="parsimony tolerance for choosing the recommended automaton")
    ap.add_argument("--reselect", action="store_true", help="skip the experiments; re-pick and re-learn from <out>/results_summary.csv")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    grid = GRID_QUICK if a.quick else GRID_FULL
    seeds = 2 if a.quick else a.seeds

    sessions, dups = load_unique_sessions(a.root)
    traces, rep = build_traces(sessions, merge_gap_s=a.merge_gap, collapse_repeats=a.collapse_repeats, min_file_share=a.min_file_share)
    if a.separate:
        corpora = {"joint": [t for t in traces if t.kind == "joint"], "solo": [t for t in traces if t.kind == "solo"]}
    else:       # one automaton over every recording: there is always a female, solo files just lack her coding
        corpora = {"all": list(traces)}
    info = {"files_found": len(sessions) + sum(len(v) for v in dups.values()), "unique_sessions": len(sessions),
            "traces": {k: len(v) for k, v in corpora.items()},
            "events": {k: sum(len(t) for t in v) for k, v in corpora.items()},
            "alphabet": {k: list(alphabet_of(v)) for k, v in corpora.items()},
            "dropped_off_repertoire_events": {f"{r}:{k}": c for (r, k), c in rep.dropped_off_repertoire.items()},
            "replicate_files_set_aside": rep.replicate_sessions,
            "replicate_noise": replicate_noise(sessions, a.merge_gap),
            "options": {"merge_gap_s": a.merge_gap, "collapse_repeats": a.collapse_repeats, "seeds": seeds}}
    json.dump(info, open(os.path.join(a.out, "data_summary.json"), "w"), indent=2)
    print(json.dumps({k: info[k] for k in ("files_found", "unique_sessions", "traces", "events")}))

    if a.final_only:
        from lfish.machines import build_three, write_machine, write_interaction, DEFAULT
        three = build_three(traces)
        if a.interaction:
            irows = write_interaction(traces, three["combined"], a.out)
            print(f"interaction: {len(irows)} cross-animal arrows -> {a.out}/automaton_interaction.*")
        info_m = {}
        for name, m in three.items():
            write_machine(name, m, a.out)
            info_m[name] = {"states": m["dfa"].n_states - 1, "traces": m["n_traces"], "events": m["n_events"],
                            "lstar_states": m["lstar_states"], "membership_queries": m["membership_queries"],
                            "unfold_lossless": m["unfold_lossless"], "lstar_agrees": m["lstar_agrees"],
                            "one_state_per_key": m["one_state_per_key"], "dropped_keys": m["dropped_keys"]}
            print(f"{name}: {info_m[name]['states']} states (one per keystroke), L* minimal={m['lstar_states']}, checks: lossless={m['unfold_lossless']} agrees={m['lstar_agrees']} 1/key={m['one_state_per_key']} dropped={m['dropped_keys']} -> {a.out}/automaton_{name}.*")
        json.dump({"params": DEFAULT, "machines": info_m}, open(os.path.join(a.out, "recommended.json"), "w"), indent=2)
        return
    if a.reselect:
        agg = []
        for r in csv.DictReader(open(os.path.join(a.out, "results_summary.csv"))):
            for k in ("states_mean", "states_sd", "coverage", "shuffled", "lift_mean", "lift_sd"):
                r[k] = float(r[k])
            agg.append(r)
    else:
        tasks = [(c, s, tr, grid, a.test_fraction) for c, tr in corpora.items() for s in range(seeds)]
        t0 = time.time()
        rows: List[dict] = []
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            for i, part in enumerate(ex.map(run_split, tasks), 1):
                rows += part
                print(f"  split {i}/{len(tasks)} done ({time.time() - t0:.0f}s)", flush=True)
        with open(os.path.join(a.out, "results_all_splits.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=sorted({k for r in rows for k in r}))
            w.writeheader()
            w.writerows(rows)
        agg = aggregate(rows)
        agg.sort(key=lambda r: (r["corpus"], r["method"], r["states_mean"]))
        with open(os.path.join(a.out, "results_summary.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(agg[0]))
            w.writeheader()
            w.writerows(agg)
        plot_pareto(agg, os.path.join(a.out, "pareto.png"))

    recs = {}
    for corpus, tr in corpora.items():
        for method in (None, "lstar", "alergia"):
            pick = pick_parsimonious(agg, corpus, method, a.tol)
            dfa = learn_final(pick, tr)
            tag = f"{corpus}_{method or 'best'}"
            recs[tag] = {**pick, "final_states_all_data": dfa.minimized().n_states}
            if method is None or method == "lstar":
                m = dfa.minimized()
                open(os.path.join(a.out, f"automaton_{tag}.dot"), "w").write(m.to_dot())
                open(os.path.join(a.out, f"automaton_{tag}.txt"), "w").write(m.describe())
                json.dump(m.to_json(), open(os.path.join(a.out, f"automaton_{tag}.json"), "w"), indent=1)
    json.dump(recs, open(os.path.join(a.out, "recommended.json"), "w"), indent=2)
    print(json.dumps({k: (v["config"], v["states_mean"], v["lift_mean"]) for k, v in recs.items()}, indent=1))


if __name__ == "__main__":
    main()
