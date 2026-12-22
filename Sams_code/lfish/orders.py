"""
orders.py - machines that remember MORE than one past behaviour.

The default machines (machines.py) have one state per keystroke: the next behaviour depends only on
the LAST one ("one past behaviour", teacher window 2).  Here the same L* pipeline is run with a longer
window, so the next behaviour may depend on the last TWO or THREE behaviours:

    past = 1  -> window 2   (the default machines; one state per keystroke)
    past = 2  -> window 3   (a state is the last two keystrokes, e.g. "R then U")
    past = 3  -> window 4   (a state is the last three keystrokes)

Same noise rule as the full machine: a window is real iff it occurs in >= 2 INDEPENDENT recordings
(a trial counts once).  No share cutoff and no coverage rule are applied (those define the common
machine, which is only drawn for one past behaviour).

How the picture is made: L* returns a MINIMAL automaton, which merges contexts with identical futures.
To read it we unfold it so that every state is labelled by the last `past` keystrokes (a state is a pair
(L* state, last keystrokes)); the unfolded machine accepts exactly the same sequences, which is checked
with `equivalent`.  Colour = the animal that made the keystroke that was just entered.
"""
import json, os, shutil, subprocess
from typing import Dict, Sequence

from .automata import DFA, equivalent
from .lstar import LStar
from .machines import DEFAULT, _color, key_letter, project, BEHAVIOUR_NAMES
from .teachers import WindowTeacher
from .traces import Trace, alphabet_of

PASTS = (2, 3)            # extra machines: remember the last two / three behaviours
MAX_DRAW_STATES = 160     # beyond this a picture is unreadable; the .dot/.txt/.json are still written


def learn_past(traces: Sequence[Trace], past: int, params: dict = DEFAULT, seed: int = 0) -> dict:
    """Learn one machine that remembers the last `past` behaviours, with L*."""
    A = alphabet_of(traces)
    teacher = WindowTeacher(traces, A, seed=seed, **{**params, "window": past + 1, "cover": 1.0})
    learner = LStar(A, teacher, ce_mode="rs")
    result = learner.run()
    t = result.trimmed()
    # unfold: state = (L* state, last `past` keystrokes); context () is the empty history = the (undrawn) start
    ids = {(t.start, ()): 0}
    todo, delta = [(t.start, ())], {}
    while todo:
        q, ctx = todo.pop()
        for a in t.alphabet:
            r = t.delta.get((q, a))
            if r is None:
                continue
            tgt = (r, (ctx + (a,))[-past:])
            if tgt not in ids:
                ids[tgt] = len(ids)
                todo.append(tgt)
            delta[(ids[(q, ctx)], a)] = ids[tgt]
    dfa = DFA(t.alphabet, 0, delta, None, len(ids))
    ctx_of = {i: c for (_, c), i in ids.items()}
    return {"dfa": dfa, "ctx": ctx_of, "past": past, "teacher": teacher,
            "lstar_states": result.trimmed().minimized().n_states,
            "unfold_lossless": equivalent(dfa.trimmed().minimized(), result.trimmed().minimized()) is None,
            "dropped_keys": sorted(set(A) - {a for (_, a) in delta})}


def _label(ctx) -> str:
    return "\\n".join(key_letter(a) for a in ctx)          # one key letter per line, oldest first


def to_dot(m: dict, title: str) -> str:
    dfa, ctx = m["dfa"], m["ctx"]
    used = {q for (q, a) in dfa.delta if q != 0} | set(dfa.delta.values())
    L = ['digraph G {', 'rankdir=LR; labelloc=t; fontname=Helvetica;', f'label="{title}";',
         'node [shape=circle,style=filled,fontname=Helvetica,fontcolor=white,width=1.15,height=1.15,fixedsize=true,margin=0,fontsize=10];',
         'edge [arrowsize=0.6];']
    for r in sorted(used):
        L.append(f'q{r} [label="{_label(ctx[r])}", fillcolor="{_color(ctx[r][-1])}"];')
    for (q, a), r in sorted(dfa.delta.items()):
        if q != 0:
            L.append(f'q{q} -> q{r} [color="{_color(a)}ff"];')
    L.append('}')
    return "\n".join(L)


def write_past(name: str, m: dict, out_dir: str) -> dict:
    """automaton_<name>_past<k>.{dot,png,txt,json}.  Returns a short summary."""
    dfa, ctx, k = m["dfa"], m["ctx"], m["past"]
    base = os.path.join(out_dir, f"automaton_{name}_past{k}")
    states = sorted({q for (q, a) in dfa.delta if q != 0})
    arrows = sum(1 for (q, a) in dfa.delta if q != 0)
    title = f"{name}: next behaviour depends on the last {k} behaviours ({len(states)} states)"
    open(base + ".dot", "w").write(to_dot(m, title))
    lines = [f"{name}, last {k} behaviours remembered: {len(states)} states, {arrows} arrows; every state is initial"]
    for q in states:
        lines.append("  after " + " ".join(key_letter(a) for a in ctx[q]) + ": "
                     + ", ".join(key_letter(a) for (s, a) in sorted(dfa.delta) if s == q))
    open(base + ".txt", "w").write("\n".join(lines))
    json.dump({"past": k, "transitions": [[list(ctx[q]), a, list(ctx[r])] for (q, a), r in sorted(dfa.delta.items()) if q != 0]},
              open(base + ".json", "w"), indent=1)
    drawn = False
    if len(states) <= MAX_DRAW_STATES and shutil.which("dot"):
        subprocess.run(["dot", "-Tpng", "-Gdpi=110", base + ".dot", "-o", base + ".png"], check=False)
        drawn = True
    return {"states": len(states), "arrows": arrows, "png": drawn, "lstar_states": m["lstar_states"],
            "unfold_lossless": m["unfold_lossless"], "dropped_keys": m["dropped_keys"]}


def build_pasts(traces: Sequence[Trace], out_dir: str, pasts=PASTS) -> Dict[str, dict]:
    """female, male and combined machines for each longer memory."""
    out = {}
    for name, tr in (("combined", list(traces)), ("female", project(traces, "F")), ("male", project(traces, "M"))):
        for k in pasts:
            out[f"{name}_past{k}"] = write_past(name, learn_past(tr, k), out_dir)
    return out
