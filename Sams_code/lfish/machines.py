"""
machines.py - the three state machines the program produces from every re-run:

    combined   one automaton over female AND male keystrokes, learned from the interleaved recordings
    female     the female's own automaton, learned from her keystrokes only
    male       the male's own automaton, learned from his keystrokes only

In all three a state IS the last keystroke ("what did the animal just do?"), so there is exactly one
state per keystroke.  That is what a window-2 corpus language is (see teachers.py): the next
keystroke is allowed iff the pair (last, next) is an allowed window.  It is the same language L*
learns, with equivalent states (e.g. two keys with identical futures) kept apart so every
keystroke has its own node; `lstar_agrees` verifies this against a real L* run.
Every state is initial (a recording may start anywhere), so no start node is drawn.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from collections import defaultdict
from typing import Dict, List, Sequence

from .automata import DFA, equivalent
from .lstar import LStar
from .teachers import WindowTeacher
from .traces import Trace, alphabet_of

# DOS AT keyboard scan code (the number in the .CPR file) -> letter printed on that key
# (same table as visualize_cpr.py).  Unknown codes fall back to the number.
KEY_LETTERS = {17: "W", 18: "E", 21: "Y", 22: "U", 23: "I", 30: "A", 31: "S", 32: "D", 35: "H",
               36: "J", 43: "\\", 44: "Z", 45: "X", 46: "C", 50: "M"}

FEMALE_COLOR, MALE_COLOR = "#1f6fb2", "#d1603d"
DEFAULT = dict(window=2, min_support=2, min_prob=0.05, rare_enrich=2.0)


def project(traces: Sequence[Trace], role: str) -> List[Trace]:
    """Keep only one animal's keystrokes ('F' or 'M') of every recording."""
    out = []
    for t in traces:
        keep = [i for i, s in enumerate(t.symbols) if s[0] == role]
        if len(keep) >= 2:
            out.append(Trace(t.id, t.group, t.kind, tuple(t.symbols[i] for i in keep),
                             tuple(t.times[i] for i in keep), t.source_files))
    return out


def key_machine(traces: Sequence[Trace], params: dict = DEFAULT, seed: int = 0):
    """Return (dfa, teacher): states = last keystroke; state 0 = 'nothing yet'."""
    A = alphabet_of(traces)
    teacher = WindowTeacher(traces, A, seed=seed, **params)
    ids: Dict[str, int] = {None: 0}
    for a in A:
        ids[a] = len(ids)
    delta = {}
    for a in A:                                   # first keystroke: anything seen
        if teacher.possible((a,)):
            delta[(0, a)] = ids[a]
    for g in teacher.allowed:                     # window 2: (last, next)
        delta[(ids[g[0]], g[1])] = ids[g[1]]
    return DFA(A, 0, delta, None, len(ids)), teacher


def lstar_agrees(dfa: DFA, teacher: WindowTeacher) -> bool:
    ref = LStar(teacher.alphabet, teacher, ce_mode="rs").run()
    return equivalent(dfa.trimmed().minimized(), ref.trimmed().minimized()) is None


def build_three(traces: Sequence[Trace], params: dict = DEFAULT) -> Dict[str, dict]:
    out = {}
    for name, tr in (("combined", list(traces)), ("female", project(traces, "F")), ("male", project(traces, "M"))):
        dfa, teacher = key_machine(tr, params)
        out[name] = {"dfa": dfa, "teacher": teacher, "n_traces": len(tr), "n_events": sum(len(t) for t in tr),
                     "lstar_agrees": lstar_agrees(dfa, teacher)}
    return out


def key_letter(sym: str) -> str:
    """'M:k35' -> 'H' (the keyboard letter); the role prefix is kept by colour, not by name."""
    n = int(sym.split(":k")[1])
    return KEY_LETTERS.get(n, str(n))


def _num(sym: str) -> str:
    return key_letter(sym).replace("\\", "\\\\")      # escaped for graphviz


def _color(sym: str) -> str:
    return FEMALE_COLOR if sym[0] == "F" else MALE_COLOR


def to_dot(dfa: DFA, title: str = "") -> str:
    """One node per keystroke, labelled with the key number, coloured by animal.
    Edges take the colour of the keystroke they consume."""
    used = {q for (q, a) in dfa.delta if q != 0} | {r for r in dfa.delta.values()}
    sym_of = {r: a for (q, a), r in dfa.delta.items()}      # state r is entered only by symbol a
    L = ['digraph G {', 'rankdir=LR; labelloc=t; fontname=Helvetica;', f'label="{title}";',
         'node [shape=circle,style=filled,fontname=Helvetica,fontcolor=white,width=0.55,fixedsize=true];',
         'edge [arrowsize=0.6];']
    for r in sorted(used):
        a = sym_of[r]
        L.append(f'q{r} [label="{_num(a)}", fillcolor="{_color(a)}"];')
    for (q, a), r in sorted(dfa.delta.items()):
        if q == 0:
            continue
        L.append(f'q{q} -> q{r} [color="{_color(a)}88"];')
    L.append('}')
    return "\n".join(L)


def write_machine(name: str, m: dict, out_dir: str) -> None:
    import os
    dfa = m["dfa"]
    base = os.path.join(out_dir, f"automaton_{name}")
    open(base + ".dot", "w").write(to_dot(dfa, f"{name}: one state per keystroke ({dfa.n_states - 1} states)"))
    names = {0: "start"}
    for (q, a), r in dfa.delta.items():
        names[r] = a
    lines = [f"{name}: {dfa.n_states - 1} states (one per keystroke); every state is initial"]
    for q in sorted(set(q for q, _ in dfa.delta) - {0}):
        lines.append(f"  after {key_letter(names[q])} ({names[q]}): " + ", ".join(key_letter(a) for (s, a) in sorted(dfa.delta) if s == q))
    open(base + ".txt", "w").write("\n".join(lines))
    json.dump({"states": {str(k): v for k, v in names.items()},
               "key_letters": {str(k): v for k, v in KEY_LETTERS.items()},
               "transitions": [[names[q], a, names[r]] for (q, a), r in sorted(dfa.delta.items()) if q != 0]},
              open(base + ".json", "w"), indent=1)
    if shutil.which("dot"):
        subprocess.run(["dot", "-Tpng", "-Gdpi=110", base + ".dot", "-o", base + ".png"], check=False)
