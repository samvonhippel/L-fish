"""
rare.py - the facts behind every RARE arrow and every rare behaviour (written to results_final/rare_report.*).

A RARE arrow is in the full machine but not in the common one (machines.py): marginal at both ends.  For each
we report how often it happened (events), in how many independent recordings (trials/animals), and its share of its
source behaviour's exits and of its target behaviour's entries.  For each behaviour we report the events and
recordings it occurs in, so "rare" can be read against how often the behaviour itself occurs.
"""
import json, os
from collections import Counter, defaultdict
from typing import Sequence
from .machines import key_letter, BEHAVIOUR_NAMES, arrows_of, project
from .traces import Trace


def _name(sym):
    L = key_letter(sym)
    n = f"{L} {BEHAVIOUR_NAMES[L]}" if L in BEHAVIOUR_NAMES else L
    return n + (" (female)" if sym[0] == "F" else " (male)") if L == "I" else n      # flee is a key of both animals


def arrow_facts(T: Sequence[Trace], arrows):
    ev, rec, out, inn = Counter(), defaultdict(set), Counter(), Counter()
    for t in T:
        for a, b in zip(t.symbols, t.symbols[1:]):
            ev[(a, b)] += 1; rec[(a, b)].add(t.group); out[a] += 1; inn[b] += 1
    rows = [dict(arrow=f"{_name(a)} -> {_name(b)}", events=ev[(a, b)], recordings=len(rec[(a, b)]),
                 share_of_source_exits=round(ev[(a, b)] / out[a], 4), share_of_target_entries=round(ev[(a, b)] / inn[b], 4))
            for a, b in sorted(arrows, key=lambda k: -ev[k])]
    return rows


def behaviour_facts(T: Sequence[Trace]):
    ev, rec = Counter(), defaultdict(set)
    for t in T:
        for s in t.symbols:
            ev[s] += 1; rec[s].add(t.group)
    n = len({t.group for t in T})
    return [dict(behaviour=_name(s), events=ev[s], recordings=len(rec[s]), of_recordings=n) for s in sorted(ev, key=lambda s: ev[s])]


def write_rare(built: dict, traces: Sequence[Trace], out_dir: str) -> dict:
    rep = {}
    for name, tr in (("female", project(traces, "F")), ("male", project(traces, "M")), ("combined", list(traces))):
        rep[name] = {"rare_arrows": arrow_facts(tr, built[name]["rare"]), "behaviours": behaviour_facts(tr)}
    json.dump(rep, open(os.path.join(out_dir, "rare_report.json"), "w"), indent=1)
    L = ["RARE arrows (real, in the full machine, marginal at both ends) and the behaviours they involve.", ""]
    for name, r in rep.items():
        L.append(f"== {name}: {len(r['rare_arrows'])} rare arrows")
        for x in r["rare_arrows"]:
            L.append(f"  {x['arrow']}: {x['events']} events in {x['recordings']} recordings; "
                     f"{x['share_of_source_exits']:.1%} of its source's exits, {x['share_of_target_entries']:.1%} of its target's entries")
        L.append("  rarest behaviours: " + "; ".join(f"{b['behaviour']} ({b['events']} events, {b['recordings']}/{b['of_recordings']} recordings)" for b in r["behaviours"][:5]))
        L.append("")
    open(os.path.join(out_dir, "rare_report.txt"), "w").write("\n".join(L))
    return rep
