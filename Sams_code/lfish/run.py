"""
run.py - the tool.  Learn the three state machines (combined, female, male) from every .CPR file.

    python -m lfish.run                       # reads the repo's .CPR files, writes results_final/
    python -m lfish.run --root PATH --out DIR

Pipeline (each step is one small module):
    cpr.py       parse the BEAST .CPR files (strict), drop exact duplicates
    traces.py    pair female + male recordings, merge by time, tag F:/M:
    teachers.py  noise-cleaned "what can happen" language answered to L*
    lstar.py     Angluin's L*  ->  minimal DFA
    machines.py  unfold to one state per keystroke, draw with keyboard letters
Noise rule and defaults: machines.DEFAULT.
"""
from __future__ import annotations

import argparse
import json
import os

from .cpr import load_unique_sessions
from .coupled import write_coupled
from .machines import DEFAULT, build_three, write_machine
from .traces import alphabet_of, build_traces


# The whole pipeline, re-runnable any time:
#   1. load every .CPR (duplicates removed)  2. build traces (all behaviours kept)
#   3. L* -> female, male and combined machines (one state per keystroke)
#   4. L* -> reactive female/male machines + composition   5. write pictures, text, json.
# Same data + same code => same output (all randomness is seeded).
def main(argv=None):
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.path.join(here, "..", ".."), help="folder searched recursively for .CPR files")
    ap.add_argument("--out", default=os.path.join(here, "..", "results_final"))
    ap.add_argument("--accept", default="", help="comma-separated key LETTERS to draw as accepting (e.g. the mating behaviour once known)")
    ap.add_argument("--merge-gap", type=float, default=0.0, help="merge same-key re-presses closer than this many seconds")
    ap.add_argument("--collapse-repeats", action="store_true", help="collapse runs of the same behaviour")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)

    sessions, dups = load_unique_sessions(a.root)
    traces, rep = build_traces(sessions, merge_gap_s=a.merge_gap, collapse_repeats=a.collapse_repeats)
    print(f"{len(sessions)} unique sessions ({sum(len(v) for v in dups.values())} duplicate files ignored), "
          f"{len(traces)} traces, {sum(len(t) for t in traces)} events, {len(alphabet_of(traces))} behaviours")

    # What went into the machines, and what was left out and why (nothing is silent).
    from .traces import EXCLUDED_KEYS
    json.dump({"files_found": len(sessions) + sum(len(v) for v in dups.values()), "unique_sessions": len(sessions),
               "traces": {"all": len(traces), "joint": sum(t.kind == "joint" for t in traces), "solo": sum(t.kind == "solo" for t in traces)},
               "events": {"all": sum(len(t) for t in traces)},
               "alphabet": sorted(alphabet_of(traces)),
               "excluded_key_presses": [{"role": r, "key": k, "events_left_out": n, "reason": EXCLUDED_KEYS.get((r, k), "outside the role's repertoire")}
                                        for (r, k), n in sorted(rep.dropped_off_repertoire.items())],
               "replicate_files_set_aside": rep.replicate_sessions, "unpaired_files": rep.unpaired},
              open(os.path.join(a.out, "data_summary.json"), "w"), indent=2)
    info = {}
    built = build_three(traces)
    from .rare import write_rare
    from .orders import build_pasts
    write_rare(built, traces, a.out)                       # facts behind every rare arrow -> rare_report.{txt,json}
    pasts = build_pasts(traces, a.out)                     # machines that remember the last 2 and 3 behaviours
    for k, v in pasts.items():
        print(f"{k}: {v['states']} states, {v['arrows']} arrows, checks ok={v['unfold_lossless']}, picture={v['png']}")
    for name, m in built.items():
        write_machine(name, m, a.out)
        info[name] = {"states": m["dfa"].n_states - 1, "traces": m["n_traces"], "events": m["n_events"],
                      "lstar_states": m["lstar_states"], "membership_queries": m["membership_queries"],
                      "unfold_lossless": m["unfold_lossless"], "lstar_agrees": m["lstar_agrees"],
                      "one_state_per_key": m["one_state_per_key"], "dropped_keys": m["dropped_keys"]}
        print(f"{name}: {info[name]['states']} states, checks ok={m['unfold_lossless'] and m['lstar_agrees']} "
              f"-> {a.out}/automaton_{name}.*")
    coupled = write_coupled(traces, a.out, accept=[x.strip().upper() for x in a.accept.split(",") if x.strip()])
    for k, v in coupled.items():
        print(f"{k} (reactive): {v['states']} states, {v['arrows']} arrows, checks ok={v['lstar_agrees'] and v['unfold_lossless']} -> {a.out}/automaton_{k}_reactive.*")
    json.dump({"params": DEFAULT, "machines": info, "reactive": coupled, "longer_memory": pasts}, open(os.path.join(a.out, "recommended.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
