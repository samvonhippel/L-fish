"""
machines.py - the three state machines the program produces from every re-run:

    combined   one automaton over female AND male keystrokes, learned from the interleaved recordings
    female     the female's own automaton, learned from her keystrokes only
    male       the male's own automaton, learned from his keystrokes only

PIPELINE (this is what produces them):
  recordings --(traces.py: clean, pair, interleave)--> traces
  traces --(teachers.py: noise-cleaned "possible behaviour" language)--> teacher
  teacher --(lstar.py: Angluin's L*, Rivest-Schapire counterexamples)--> minimal DFA
  minimal DFA --(unfold)--> one state per keystroke  --> drawing (letters, colours)
L* is the learner for all three machines.  Two safety checks are recorded per machine:
`unfold_lossless` (unfolding changed no accepted sequence) and `lstar_agrees` (L*'s answer equals
an independent direct construction of the same language).

With window 2 a state is just the last keystroke, which is why one state per keystroke is a
faithful picture.  Every state is initial (a recording may start anywhere), so no start node is drawn.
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

# CPR event number -> the letter printed on the key the observer pressed, as used in the redone
# ethograms (ethograms_all.pdf, Dec 2026).  The event number is the DOS AT scan code MINUS ONE
# (e.g. event 17 is the E key, not W): checked against session 1 (F1T164.CPR), whose event counts
# 4/17/12/1/9 match the ethogram's E/R/U/I/O bouts.  Unknown numbers fall back to the number.
# Event 50 is read as the M key (the ethograms label it ",/M"); the data contain no event 47 (B, bite)
# and no event 49, so event 50 is the only key for chase / bite.
KEY_LETTERS = {17: "E", 18: "R", 21: "U", 22: "I", 23: "O",
               30: "S", 31: "D", 32: "F", 35: "J", 36: "K",
               43: "Z", 44: "X", 45: "C", 46: "V", 47: "B", 50: "M"}

# Behaviour names, by key letter: the full key list confirmed by Dr. von Hippel's e-mail of 25 Dec 2026 (after
# re-watching the video and checking his dissertation).  Females: E bump left, R head up left, U head up right,
# I flee, O bump right.  Males: J zig zagging, B biting, K leading, V creeping through, F fanning, D gluing,
# S boring, Z digging, C bringing material, X placing material, M chase.  (B never occurs in our recordings.)
# Male event 22 = I = flee occurs 10 times in male files (kept; see traces.EXCLUDED_KEYS).
BEHAVIOUR_NAMES = {"E": "bump left", "R": "head up left", "U": "head up right", "I": "flee", "O": "bump right",
                   "S": "bore", "D": "glue", "F": "fan", "J": "zig zag", "K": "lead",
                   "Z": "dig", "C": "bring material", "X": "place material", "V": "creep",
                   "B": "bite", "M": "chase"}

FEMALE_COLOR, MALE_COLOR = "#1f6fb2", "#d1603d"
# Arrows that are real but RARE are drawn faint (same hue, low opacity); common arrows are drawn solid.
STRONG, WEAK = "ff", "40"
# Noise rule (see teachers.py), chosen by cross-validation on held-out trials (calibration/cutoff_study.py):
#   FULL machine   an arrow a->b is real iff it occurs in >= 2 different recordings.  Held-out
#                  prediction got steadily WORSE as any share cutoff (1% ... 10%) was added, and was
#                  flat for 1..10 recordings (2 is within 0.001 nats of the best, and keeps every
#                  behaviour, including the male flee that is seen in only 2 recordings).
#   COMMON machine the full machine's arrows that are main routes at EITHER end: one of the commonest exits of
#                  its source (until they account for 99% of that node's departures) or one of the commonest
#                  entries of its target (until they account for 99% of its arrivals).  Rare = an arrow that is
#                  marginal at BOTH ends, so rarity is judged against the arrow's own two behaviours, never
#                  against the total number of transitions.  The target-end test keeps the single way into a
#                  rare behaviour (head up right -> flee is 0.2% of head-up's exits but all of flee's arrivals).
#                  Held-out prediction is the same as the full machine's (see calibration/cutoff_study.py).
DEFAULT = dict(window=2, min_support=2, min_prob=0.0, cover=1.0)
COMMON_COVER = 0.99
DEFAULT_COMMON = dict(DEFAULT, cover=COMMON_COVER)


def project(traces: Sequence[Trace], role: str) -> List[Trace]:
    """Keep only one animal's keystrokes ('F' or 'M') of every recording.
    A trial has a left-male and a right-male trace that share ONE female, so the female's stream is
    kept once per trial (otherwise every female event would be counted twice)."""
    out, seen_f = [], set()
    for t in traces:
        keep = [i for i, s in enumerate(t.symbols) if s[0] == role]
        if len(keep) >= 2:
            syms = tuple(t.symbols[i] for i in keep)
            if role == "F":
                if (t.group, syms) in seen_f:
                    continue
                seen_f.add((t.group, syms))
            out.append(Trace(t.id, t.group, t.kind, syms,
                             tuple(t.times[i] for i in keep), t.source_files))
    return out


def unfold(dfa: DFA, key=lambda a: a) -> DFA:
    """Give every keystroke its own state, starting from an L* result.

    L* returns a MINIMAL automaton: states with identical futures are merged (e.g. two keys
    that can be followed by exactly the same keys become ONE state).  For reading the picture
    we want one state per keystroke instead.  The unfolding is lossless: a new state is a pair
    (L* state reached, keystroke that led there), and it has exactly the outgoing arrows of the
    L* state it came from.  So the unfolded machine accepts exactly the same sequences
    (checked in `build_three` with `equivalent`).  State 0 is the empty history ("nothing
    pressed yet"); because every state is initial it is not drawn.
    """
    t = dfa.trimmed()
    ids = {("start", None): 0}                    # (L* state, entering keystroke) -> new state
    todo = [(t.start, None)]
    delta = {}
    while todo:
        node = todo.pop()
        q = node[0]
        src = ids[("start", None)] if node == (t.start, None) else ids[node]
        for a in t.alphabet:
            r = t.delta.get((q, a))
            if r is None:
                continue                          # arrow absent from L*'s answer: keep it absent
            tgt = (r, key(a))            # key(a): what identifies a state for the reader (default: the symbol)
            if tgt not in ids:
                ids[tgt] = len(ids)
                todo.append(tgt)
            delta[(src, a)] = ids[tgt]
    return DFA(t.alphabet, 0, delta, None, len(ids))


def learn_machine(traces: Sequence[Trace], params: dict = DEFAULT, seed: int = 0):
    """Learn ONE machine with L*, then unfold it to one state per keystroke.

    1. Build the teacher from the (noise-cleaned) recordings: WindowTeacher.  Its parameters
       (min_support, min_prob, rare_enrich) ARE the noise cleaning, see teachers.py.
    2. Run Angluin's L* (Rivest-Schapire counterexamples) against that teacher.
    3. Unfold the minimal result so each keystroke has a state of its own.
    Returns (machine, lstar_result, teacher, learner).
    """
    A = alphabet_of(traces)
    teacher = WindowTeacher(traces, A, seed=seed, **params)
    learner = LStar(A, teacher, ce_mode="rs")
    result = learner.run()
    return unfold(result), result, teacher, learner


def window_reference(teacher: WindowTeacher) -> DFA:
    """INDEPENDENT construction of the same language without L*, used only to check L*.
    With window 2 the language is 'a pair (last, next) is allowed', so a state is simply
    the last keystroke."""
    ids: Dict[str, int] = {None: 0}
    for a in teacher.alphabet:
        ids[a] = len(ids)
    delta = {}
    for a in teacher.alphabet:
        if teacher.possible((a,)):
            delta[(0, a)] = ids[a]
    for g in teacher.allowed:
        delta[(ids[g[0]], g[1])] = ids[g[1]]
    return DFA(teacher.alphabet, 0, delta, None, len(ids))


def arrows_of(dfa: DFA) -> set:
    """The (source keystroke, next keystroke) arrows of an unfolded machine (start state excluded)."""
    sym_of = {r: a for (q, a), r in dfa.delta.items()}
    return {(sym_of[q], a) for (q, a) in dfa.delta if q != 0}


def build_three(traces: Sequence[Trace], params: dict = DEFAULT) -> Dict[str, dict]:
    """The three machines: combined (both animals interleaved), female only, male only.
    Female/male-only machines are learned from each animal's keystrokes alone (`project`)."""
    out = {}
    for name, tr in (("combined", list(traces)), ("female", project(traces, "F")), ("male", project(traces, "M"))):
        machine, result, teacher, learner = learn_machine(tr, params)
        common = learn_machine(tr, {**params, "cover": COMMON_COVER})[0]
        ref = window_reference(teacher)
        out[name] = {"dfa": machine, "common_dfa": common, "rare": arrows_of(machine) - arrows_of(common), "teacher": teacher, "traces": tr, "n_traces": len(tr), "n_events": sum(len(t) for t in tr),
                     "lstar_states": result.trimmed().minimized().n_states,
                     "membership_queries": learner.n_membership, "equivalence_queries": learner.n_equivalence,
                     # safety checks: unfolding changed nothing, and L* matches the direct construction
                     "unfold_lossless": equivalent(machine.trimmed().minimized(), result.trimmed().minimized()) is None,
                     "lstar_agrees": equivalent(ref.trimmed().minimized(), result.trimmed().minimized()) is None,
                     "one_state_per_key": machine.n_states - 1 == len({a for (_, a) in machine.delta}),
                     # keys the noise rule judged to be error (no allowed transition at all)
                     "dropped_keys": sorted(set(alphabet_of(tr)) - {a for (_, a) in machine.delta})}
    return out


def key_letter(sym: str) -> str:
    """'M:k35' -> 'H' (the keyboard letter); the role prefix is kept by colour, not by name."""
    n = int(sym.split(":k")[1])
    return KEY_LETTERS.get(n, str(n))


def key_name(sym: str) -> str:
    """'M:k32' -> 'D glue' when the behaviour is known, else just the letter."""
    L = key_letter(sym)
    return f"{L} {BEHAVIOUR_NAMES[L]}" if L in BEHAVIOUR_NAMES else L


# Display label for a symbol: the keyboard letter, backslash-escaped for graphviz.
def _num(sym: str) -> str:
    return key_letter(sym).replace("\\", "\\\\")      # escaped for graphviz


# Blue for female symbols (F:...), orange for male symbols (M:...).
def _color(sym: str) -> str:
    return FEMALE_COLOR if sym[0] == "F" else MALE_COLOR


def to_dot(dfa: DFA, title: str = "", rare: set = frozenset()) -> str:
    """One node per keystroke, labelled with the key number, coloured by animal.
    Edges take the colour of the keystroke they consume."""
    used = {q for (q, a) in dfa.delta if q != 0} | {r for r in dfa.delta.values()}
    sym_of = {r: a for (q, a), r in dfa.delta.items()}      # state r is entered only by symbol a
    L = ['digraph G {', 'rankdir=LR; labelloc=t; fontname=Helvetica;', f'label="{title}";',
         'node [shape=circle,style=filled,fontname=Helvetica,fontcolor=white,width=1.15,height=1.15,fixedsize=true,margin=0,fontsize=10];',
         'edge [arrowsize=0.6];']
    for r in sorted(used):
        a = sym_of[r]
        L.append(f'q{r} [label="{_num(a)}{(chr(92) + "n" + BEHAVIOUR_NAMES[key_letter(a)]) if key_letter(a) in BEHAVIOUR_NAMES else ""}", fillcolor="{_color(a)}"];')
    for (q, a), r in sorted(dfa.delta.items()):
        if q == 0:
            continue
        L.append(f'q{q} -> q{r} [color="{_color(a) + (WEAK if (sym_of[q], a) in rare else STRONG)}"];')
    L.append('}')
    return "\n".join(L)


# Write one machine as .dot (graph), .png (rendered if graphviz exists), .txt (human-readable
# transition list) and .json (machine-readable).  Rerunning overwrites, so outputs never go stale.
def write_machine(name: str, m: dict, out_dir: str) -> None:
    """Writes the FULL machine as automaton_<name>.* (rare arrows faint) and the COMMON machine as
    automaton_<name>_common.* (no rare arrows)."""
    prob = transition_shares(m["traces"]) if "traces" in m else {}
    _write_one(name, m["dfa"], out_dir, m.get("rare", set()), prob)
    if "common_dfa" in m:
        _write_one(name + "_common", m["common_dfa"], out_dir, set(), prob)


def transition_shares(traces: Sequence[Trace]) -> dict:
    """{(a, b): share of the departures from a that go to b}, counted over every consecutive pair in the
    recordings (events, so a long recording weighs more).  Written to the txt and json files only;
    the pictures stay plain automata."""
    from collections import Counter
    c, tot = Counter(), Counter()
    for t in traces:
        for a, b in zip(t.symbols, t.symbols[1:]):
            c[(a, b)] += 1; tot[a] += 1
    return {k: v / tot[k[0]] for k, v in c.items()}


def _write_one(name: str, dfa, out_dir: str, rare: set, prob: dict = None) -> None:
    prob = prob or {}
    import os
    base = os.path.join(out_dir, f"automaton_{name}")
    note = "  (faint arrows: real but rare)" if rare else ""
    open(base + ".dot", "w").write(to_dot(dfa, f"{name}: one state per keystroke ({dfa.n_states - 1} states){note}", rare))
    names = {0: "start"}
    for (q, a), r in dfa.delta.items():
        names[r] = a
    lines = [f"{name}: {dfa.n_states - 1} states (one per keystroke); every state is initial"]
    for q in sorted(set(q for q, _ in dfa.delta) - {0}):
        lines.append(f"  after {key_letter(names[q])} ({names[q]}): " + ", ".join(
            key_letter(a) + ("*" if (names[q], a) in rare else "") + (f" {100 * prob[(names[q], a)]:.1f}%" if (names[q], a) in prob else "")
            for (s, a) in sorted(dfa.delta) if s == q))
    if rare:
        lines.append("  * = real but rare arrow (not in the common machine)")
    open(base + ".txt", "w").write("\n".join(lines))
    json.dump({"states": {str(k): v for k, v in names.items()},
               "key_letters": {str(k): v for k, v in KEY_LETTERS.items()},
               "transitions": [[names[q], a, names[r], "rare" if (names[q], a) in rare else "common", round(prob.get((names[q], a), 0.0), 4)]
                               for (q, a), r in sorted(dfa.delta.items()) if q != 0]},
              open(base + ".json", "w"), indent=1)
    if shutil.which("dot"):
        subprocess.run(["dot", "-Tpng", "-Gdpi=110", base + ".dot", "-o", base + ".png"], check=False)


# Opt-in (not run by default): the cross-animal interaction table and its picture.
def write_interaction(traces: Sequence[Trace], combined: dict, out_dir: str) -> list:
    import os
    rows = interaction(traces, combined["dfa"])
    base = os.path.join(out_dir, "automaton_interaction")
    open(base + ".dot", "w").write(interaction_dot(rows))
    json.dump(rows, open(base + ".json", "w"), indent=1)
    if shutil.which("dot"):
        subprocess.run(["dot", "-Tpng", "-Gdpi=110", base + ".dot", "-o", base + ".png"], check=False)
    return rows


def interaction(traces: Sequence[Trace], machine: DFA) -> list:
    """The cross-animal arrows of the combined machine, with association strength.

    For an arrow a->b between DIFFERENT animals (a female then b male, or the reverse):
        count   how often b immediately followed a
        cond    P(next = b | last = a)                      = count / (all events following a)
        base    P(next = b) over all steps                   = arrivals(b) / all steps
        lift    cond / base   (> 1: b follows a more often than its overall frequency predicts;
                               this is the standard lag-sequential-analysis yardstick)
    Only arrows that survived the noise rule (they are in `machine`) are reported.
    """
    from collections import Counter
    pair, out, arr, steps = Counter(), Counter(), Counter(), 0
    for t in traces:
        for a, b in zip(t.symbols, t.symbols[1:]):
            pair[(a, b)] += 1; out[a] += 1; arr[b] += 1; steps += 1
    kept = {(q, a) for (q, a) in machine.delta if q != 0}
    sym_of = {r: a for (q, a), r in machine.delta.items()}
    rows = []
    for (q, b) in kept:
        a = sym_of[q]
        if a[0] == b[0]:
            continue
        c = pair[(a, b)]
        rows.append({"from": a, "to": b, "count": c, "cond": c / out[a],
                     "lift": (c / out[a]) / (arr[b] / steps)})
    return sorted(rows, key=lambda r: -r["lift"])


def interaction_dot(rows: list) -> str:
    """Two columns: female keystrokes on the left, male on the right.  Arrows crossing between
    them are the interaction; width = how often, label = lift (x chance)."""
    L = ['digraph G {', 'rankdir=LR; labelloc=t; fontname=Helvetica; nodesep=0.3; ranksep=3;',
         'label="Interaction: who reacts to whom (arrow label = lift over chance)";',
         'node [shape=circle,style=filled,fontname=Helvetica,fontcolor=white,width=1.15,height=1.15,fixedsize=true,margin=0,fontsize=10];',
         'edge [fontname=Helvetica,fontsize=9];']
    fem = sorted({r["from"] for r in rows if r["from"][0] == "F"} | {r["to"] for r in rows if r["to"][0] == "F"})
    mal = sorted({r["from"] for r in rows if r["from"][0] == "M"} | {r["to"] for r in rows if r["to"][0] == "M"})
    L.append('{rank=same; ' + " ".join(f'"{s}"' for s in fem) + '}')
    L.append('{rank=same; ' + " ".join(f'"{s}"' for s in mal) + '}')
    for s in fem + mal:
        L.append(f'"{s}" [label="{_num(s)}", fillcolor="{_color(s)}"];')
    mx = max((r["count"] for r in rows), default=1)
    for r in rows:
        col = MALE_COLOR if r["to"][0] == "M" else FEMALE_COLOR      # colour = the animal that REACTS
        L.append(f'"{r["from"]}" -> "{r["to"]}" [color="{col}", penwidth={0.5 + 4.5 * r["count"] / mx:.2f}, '
                 f'label="{r["lift"]:.1f}x"];')
    L.append('}')
    return "\n".join(L)


# ----------------------------------------------------------------------------------------------
# COMPOSING the female and male machines (not just learning a joint one)
# ----------------------------------------------------------------------------------------------
# There is more than one way to compose two automata, and they differ in how much they let the
# two components move together:
#   synchronous product  both components must take a step on every symbol (lock-step).
#                        Only sensible when they share the alphabet.  NOT what we want.
#   asynchronous product (interleaving / shuffle)  each symbol moves ONLY the component that owns
#                        it; the other stays put.  The components act independently, so the
#                        language is every interleaving of a female word and a male word.
#                        With disjoint alphabets (F: vs M: tags) this is still deterministic.
#   coupled composition  asynchronous, plus constraints that tie the two together (a female step
#                        enabled only in certain male states, or an I/O link where one animal's
#                        output is the other's input, as on the task sheet).  The learned
#                        `combined` machine is the data-driven version of this: its arrows may
#                        depend on both animals' recent behaviour.
# Comparing the independent (asynchronous) composition with the learned combined machine measures
# the INTERACTION: whatever the combined machine explains that independence cannot.

def async_product(female: DFA, male: DFA) -> DFA:
    """Asynchronous (interleaving) product.  State (qf, qm) is encoded qf * |Q_M| + qm; every state
    is initial in the data, and (0, 0) is the 'nothing yet' state."""
    nf, nm = female.n_states, male.n_states
    alphabet = tuple(female.alphabet) + tuple(male.alphabet)
    delta = {}
    for qf in range(nf):
        for qm in range(nm):
            q = qf * nm + qm
            for (p, a), r in female.delta.items():
                if p == qf:
                    delta[(q, a)] = r * nm + qm          # female moves, male stays
            for (p, a), r in male.delta.items():
                if p == qm:
                    delta[(q, a)] = qf * nm + r          # male moves, female stays
    return DFA(alphabet, 0, delta, None, nf * nm)
