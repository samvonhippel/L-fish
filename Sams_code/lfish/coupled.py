"""
coupled.py - the female and male models as REACTIVE machines, composed asynchronously.

The task sheet says each animal follows an automaton P = (I, O, S, T) whose input I is the OTHER
animal's behaviour and whose output O is its OWN.  This module implements exactly that.

  animal X's machine   state  = X's own last behaviour                    (S)
                       input  = the partner's most recent behaviour       (I)
                       output = X's next behaviour                        (O)
                       arrow  a --[i]--> b   "after doing a, while the partner's latest behaviour is i,
                                              the animal may do b"        (T)

  composition (female ||| male)   an ASYNCHRONOUS product: global state (qF, qM) = (female's last,
        male's last).  Each step is ONE animal acting, and it is licensed by that animal's machine
        reading the other's CURRENT state as its input.  So:
          * not lock-step: only the animal that acts moves (interleaving, a nondeterministic
            choice of who acts next);
          * not independent: a move can be enabled or blocked by what the partner is doing
            (guarded / I-O coupling);
          * it contains the independent (shuffle) product as the special case in which the input
            is ignored.

Both machines are learned with L* (Angluin) from a teacher built on the noise-cleaned recordings,
exactly like the other machines (see teachers.py for the noise rule; the same rule is used here:
an arrow is real iff it occurs in >= k recordings and carries >= p (5% by default) of the traffic ARRIVING at its
target, where the target is "behaviour b performed while the partner's latest behaviour is i").
"""
from __future__ import annotations

import random
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Sequence, Set, Tuple

from .automata import DFA, equivalent
from .lstar import LStar
from .machines import unfold
from .traces import Trace

NONE = None          # "nothing yet"
IDLE = "~"           # partner is doing nothing right now (mode "ongoing")
DEFAULT_IO = dict(min_support=2, min_prob=0.0, cover=1.0)   # same rule as machines.DEFAULT: >= 2 recordings; the COMMON machine adds cover=0.99 per (own last, partner input) node
# Which partner signal each animal reads (chosen by an earlier comparison of the options): the female reacts to the male's latest
# behaviour, the male to the female's behaviour still IN PROGRESS (or "idle").
DEFAULT_MODES = {"F": "latest", "M": "ongoing"}


# 'F' or 'M': the animal that produced a symbol like 'F:k17'.
def role_of(sym: str) -> str:
    return sym[0]


def io_events(trace: Trace, role: str, mode: str = "latest"):
    """For every event of `role`: (own_last, partner_input, symbol).

    mode "latest":  partner_input = the partner's most recently STARTED behaviour (a latch: it
                    stays the input until the partner starts another).
    mode "ongoing": partner_input = the partner's behaviour that is still IN PROGRESS at this
                    event's onset, or IDLE if the partner has stopped (uses the key release times
                    that "latest" ignores)."""
    own = partner = NONE
    p_end = -1.0
    for n, s in enumerate(trace.symbols):
        if role_of(s) == role:
            if mode == "ongoing":
                inp = partner if (partner is not NONE and p_end > trace.times[n]) else (IDLE if partner is not NONE else NONE)
            else:
                inp = partner
            yield own, inp, s
            own = s
        else:
            partner = s
            if mode == "ongoing":
                p_end = trace.ends[n]


def learn_triples(traces: Sequence[Trace], role: str, min_support: int, min_prob: float, mode: str = "latest",
                  rescue_recordings: int = 0, rescue_min_share: float = 0.0, either_node: bool = False, cover: float = 1.0) -> Set[tuple]:
    """The noise rule on (own_last a, partner_last i, next b) triples.
    An arrow is kept if it occurs in >= min_support recordings AND carries >= min_prob of the arrivals
    at (partner input i, next b); RESCUE: an arrow seen in >= rescue_recordings recordings is kept even
    below min_prob (unless it is under rescue_min_share of both the arrivals at its target and the departures from its source), because an observer slip does not recur across many independent recordings."""
    c, sup, arr, src = Counter(), defaultdict(set), Counter(), Counter()
    for k, t in enumerate(traces):
        for a, i, b in io_events(t, role, mode):
            src[(a, i)] += 1
            c[(a, i, b)] += 1
            sup[(a, i, b)].add(t.group)      # independent recordings = trials, not left/right traces
            arr[(i, b)] += 1
    allowed = set()
    for (a, i, b), n in c.items():
        if len(sup[(a, i, b)]) < min_support:
            continue
        if a is NONE or n / arr[(i, b)] >= min_prob or (either_node and n / src[(a, i)] >= min_prob) or (rescue_recordings and len(sup[(a, i, b)]) >= rescue_recordings and not (n / arr[(i, b)] < rescue_min_share and n / src[(a, i)] < rescue_min_share)):    # a is NONE: first event, any state may start
            allowed.add((a, i, b))
    if cover < 1.0:
        # COMMON arrows, judged against the arrow's own two nodes: kept if it is among the commonest exits of
        # its source node (own last, partner input) until they cover `cover` of its departures, OR among the
        # commonest entries of its target step (partner input, next) until they cover `cover` of its arrivals.
        def top(groupkey):
            by = defaultdict(list)
            for k in allowed:
                by[groupkey(k)].append((c[k], str(k[2]), k))
            kept = set()
            for lst in by.values():
                lst.sort(key=lambda x: (-x[0], x[1]))
                tot = sum(x[0] for x in lst); cum = 0
                for n, _, k in lst:
                    if cum / tot >= cover:
                        break
                    kept.add(k); cum += n
            return kept
        allowed = top(lambda k: (k[0], k[1])) | top(lambda k: (k[1], k[2]))
    return allowed


# Encode one reactive step as a single L* symbol 'partner>own', e.g. 'M:k30>F:k17'.
def _pair(i, b) -> str:
    return f"{'-' if i is NONE else i}>{b}"


class IOTeacher:
    """Teacher for L*: words over 'input>output' symbols; a word is possible iff each step is an
    allowed triple given the previous step's OUTPUT (the state is the animal's own last behaviour)."""

    def __init__(self, triples: Set[tuple], seed: int = 0, n_walks: int = 600, walk_len: int = 14):
        self.triples = triples
        self.A = {(a, _pair(i, b)) for a, i, b in triples if a is not NONE}     # (own_last, step)
        self.first = {_pair(i, b) for a, i, b in triples}                         # any step may start
        self.alphabet = tuple(sorted(self.first))
        self.n_membership = self.n_equivalence = 0
        self.seed, self.n_walks, self.walk_len = seed, n_walks, walk_len
        self.supported = sorted({(p1, p2) for (a, p2) in self.A for p1 in self.alphabet
                                 if p1.split(">", 1)[1] == a})

    # A word of steps is possible iff its first step is allowed from the unknown start and every
    # later step is an allowed triple given the previous step's own output.
    def possible(self, w) -> bool:
        if not w:
            return True
        if w[0] not in self.first:
            return False
        return all((w[k].split(">", 1)[1], w[k + 1]) in self.A for k in range(len(w) - 1))

    # L* membership query (counted for reporting).
    def membership(self, w) -> bool:
        self.n_membership += 1
        return self.possible(w)

    # Shortest prefix of w on which the hypothesis and the teacher differ, else None.
    def _first_disagreement(self, hyp: DFA, w):
        q = hyp.start
        if (q in hyp.accepting) != self.possible(()):
            return ()
        for n, a in enumerate(w):
            q = hyp.delta.get((q, a))
            p = w[:n + 1]
            if (q is not None and q in hyp.accepting) != self.possible(p):
                return p
            if q is None and not self.possible(p):
                return None
        return None

    # L* equivalence query, approximated by testing: first every supported two-step pattern, then
    # random walks (seeded).  Returns a counterexample word or None if none was found.
    def equivalence(self, hyp: DFA):
        self.n_equivalence += 1
        for g in self.supported:
            ce = self._first_disagreement(hyp, g)
            if ce is not None:
                return ce
        rng = random.Random(self.seed * 1_000_003 + self.n_equivalence)
        for _ in range(self.n_walks):
            w = ()
            for _ in range(self.walk_len):
                ok = [a for a in self.alphabet if self.possible(w + (a,))]
                a = rng.choice(self.alphabet) if (not ok or rng.random() < 0.15) else rng.choice(ok)
                w = w + (a,)
                ce = self._first_disagreement(hyp, w)
                if ce is not None:
                    return ce
                if not self.possible(w):
                    break
        return None


def reference_dfa(teacher: IOTeacher) -> DFA:
    """Direct (L*-free) construction of the same language, used only as a check."""
    ids = {None: 0}
    for s in teacher.alphabet:
        ids[s.split(">", 1)[1]] = ids.get(s.split(">", 1)[1], len(ids))
    delta = {}
    for s in teacher.first:
        delta[(0, s)] = ids[s.split(">", 1)[1]]
    for a, s in teacher.A:
        if a in ids:        # an arrow out of a behaviour that no kept arrow leads to can never fire (common machines)
            delta[(ids[a], s)] = ids[s.split(">", 1)[1]]
    return DFA(teacher.alphabet, 0, delta, None, len(ids))


class IOMachine:
    """One animal's learned reactive machine."""

    def __init__(self, role: str, triples: Set[tuple], dfa: DFA, checks: dict, mode: str = "latest"):
        self.role, self.triples, self.dfa, self.checks, self.mode = role, triples, dfa, checks, mode

    # Is `sym` allowed as the animal's next behaviour, given its last behaviour and the partner's input?
    def licensed(self, own, partner, sym) -> bool:
        if (own, partner, sym) in self.triples:
            return True
        # unknown start: the very first event may begin in any state
        return own is NONE and any(i == partner and b == sym for (_, i, b) in self.triples)

    def edges(self) -> Dict[Tuple[str, str], Set[str]]:
        """(a, b) -> set of partner behaviours that enable the arrow a -> b."""
        e = defaultdict(set)
        for a, i, b in self.triples:
            if a is not NONE:
                e[(a, b)].add(i)
        return e


# Learn one animal's reactive machine: noise rule -> triples -> L* (minimal DFA) -> unfold to one
# state per keystroke.  Two self-checks are stored: L* agrees with a direct construction, and the
# unfold step lost nothing.
def learn_io_machine(traces: Sequence[Trace], role: str, params: dict = DEFAULT_IO, seed: int = 0, mode: str = "latest") -> IOMachine:
    triples = learn_triples(traces, role, params["min_support"], params["min_prob"], mode, params.get("rescue_recordings", 0), params.get("rescue_min_share", 0.0), params.get("either_node", False), params.get("cover", 1.0))
    return machine_from_triples(triples, role, seed, mode)


# The L* + unfold + checks half of learn_io_machine, usable on ANY set of allowed triples (the
# consensus machine in consensus.py feeds it the arrows that survive the vote).
def machine_from_triples(triples: Set[tuple], role: str, seed: int = 0, mode: str = "latest") -> IOMachine:
    teacher = IOTeacher(triples, seed=seed)
    learner = LStar(teacher.alphabet, teacher, ce_mode="rs")
    res = learner.run()
    machine = unfold(res, key=lambda s: s.split(">", 1)[1])
    ref = reference_dfa(teacher)
    checks = {"lstar_states": res.trimmed().minimized().n_states, "membership_queries": learner.n_membership,
              "lstar_agrees": equivalent(ref.trimmed().minimized(), res.trimmed().minimized()) is None,
              "unfold_lossless": equivalent(machine.trimmed().minimized(), res.trimmed().minimized()) is None,
              "states": machine.n_states - 1}
    return IOMachine(role, triples, machine, checks, mode)


class Composition:
    """Asynchronous, input-coupled composition of the female and male reactive machines."""

    def __init__(self, female: IOMachine, male: IOMachine):
        self.m = {"F": female, "M": male}

    # For each step of the joint word, is it allowed by that animal's own machine given the partner's
    # input at that moment?  (the composition's single step rule)
    def licensed(self, word: Sequence[str]) -> List[bool]:
        """Teacher-forced: the global state is read off the observed word (last F, last M), and
        each event must be licensed by its owner's machine given the partner's current state."""
        last = {"F": NONE, "M": NONE}
        out = []
        for s in word:
            r = role_of(s)
            other = "M" if r == "F" else "F"
            out.append(self.m[r].licensed(last[r], last[other], s))
            last[r] = s
        return out

    def licensed_trace(self, trace: Trace) -> List[bool]:
        """Same as `licensed` but for a Trace, so each machine can read the partner the way it was
        learned (latest-started or in-progress, which needs the end times)."""
        evs = {r: iter(io_events(trace, r, self.m[r].mode)) for r in "FM"}
        out = []
        for s in trace.symbols:
            a, i, b = next(evs[role_of(s)])
            out.append(self.m[role_of(s)].licensed(a, i, b))
        return out

    # Share of steps of `word` licensed by the composition (1.0 for an empty word).
    def explained_fraction(self, word: Sequence[str]) -> float:
        l = self.licensed(word)
        return sum(l) / len(l) if l else 1.0


# ----------------------------------------------------------------------------------------------
# drawing and output
# ----------------------------------------------------------------------------------------------
def _node_label(sym: str) -> str:
    """Node text: letter, plus the behaviour name on a second line when it is known."""
    from .machines import key_letter, BEHAVIOUR_NAMES
    if sym == IDLE:
        return "idle"
    L = key_letter(sym)
    return (L.replace("\\", "\\\\") + "\\n" + BEHAVIOUR_NAMES[L]) if L in BEHAVIOUR_NAMES else L.replace("\\", "\\\\")


def _letter(sym: str) -> str:
    from .machines import key_letter
    return "idle" if sym == IDLE else key_letter(sym)


def io_dot(machine: IOMachine, partner_alphabet: Sequence[str], accept: Sequence[str] = (), probs=None, rare: set = frozenset()) -> str:
    """One node per own keystroke (colour = animal); an arrow a -> b is labelled with the partner
    letters that ENABLE it ('*' if nearly any partner behaviour does).  `probs` {(a, b): P(b | a)} sets
    the line width and adds the percentage to the label.  `accept` = key letters
    drawn as accepting (double circle), e.g. the mating behaviour once it is known."""
    from .machines import FEMALE_COLOR, MALE_COLOR, STRONG, WEAK
    col = FEMALE_COLOR if machine.role == "F" else MALE_COLOR
    pc = MALE_COLOR if machine.role == "F" else FEMALE_COLOR
    name = "female" if machine.role == "F" else "male"
    edges = machine.edges()
    nodes = sorted({a for a, _ in edges} | {b for _, b in edges})
    esc = lambda l: l.replace("\\", "\\\\")
    L = ["digraph G {", "rankdir=LR; labelloc=t; fontname=Helvetica;",
         f'label="{name} reacting: arrow label = partner\'s {"behaviour in progress (idle = none)" if machine.mode == "ongoing" else "latest behaviour"} that enables the arrow{"  (faint arrows: real but rare)" if rare else ""}";',
         'node [shape=circle,style=filled,fontname=Helvetica,fontcolor=white,width=1.15,height=1.15,fixedsize=true,margin=0,fontsize=10];',
         'edge [fontname=Helvetica,fontsize=9];']
    for n in nodes:
        shape = "doublecircle" if _letter(n) in accept else "circle"
        L.append(f'"{n}" [label="{_node_label(n)}", fillcolor="{col}", shape={shape}];')
    big = max(1, int(0.8 * len(partner_alphabet)))
    for (a, b), ins in sorted(edges.items()):
        ins = {i for i in ins if i is not NONE}
        lab = "*" if len(ins) >= big else ",".join(sorted(esc(_letter(i)) for i in ins))
        if probs and (a, b) in probs:
            pr = probs[(a, b)]
            L.append(f'"{a}" -> "{b}" [color="{col}88", fontcolor="{pc}", label="{lab}  {100 * pr:.0f}%", penwidth={0.5 + 6 * pr:.2f}];')
        else:
            ec = col + (WEAK if (a, b) in rare else STRONG)
            L.append(f'"{a}" -> "{b}" [color="{ec}", fontcolor="{pc}", label="{lab}"];')
    L.append("}")
    return "\n".join(L)


def build_coupled(traces: Sequence[Trace], params: dict = DEFAULT_IO, modes: dict = DEFAULT_MODES):
    """Learn both reactive machines (from courtship trials where BOTH animals are recorded) and compose them."""
    joint = [t for t in traces if t.kind == "joint"]
    f, m = learn_io_machine(joint, "F", params, mode=modes["F"]), learn_io_machine(joint, "M", params, mode=modes["M"])
    return f, m, Composition(f, m)


# Write pictures/text/json for both reactive machines plus composition.txt (its definition and
# the amount of training data).
def write_coupled(traces: Sequence[Trace], out_dir: str, accept: Sequence[str] = (), params: dict = DEFAULT_IO, modes: dict = DEFAULT_MODES) -> dict:
    import json, os, shutil, subprocess
    from collections import Counter
    from .weighted import WeightedIO
    from .traces import alphabet_of
    joint = [t for t in traces if t.kind == "joint"]
    f, m, comp = build_coupled(traces, params, modes)
    alph = {"F": sorted({s for t in joint for s in t.symbols if s[0] == "F"}),
            "M": sorted({s for t in joint for s in t.symbols if s[0] == "M"})}
    info = {}
    common_params = {**params, "cover": 0.99}
    for mach, cmach in ((f, learn_io_machine(joint, "F", common_params, mode=modes["F"])),
                        (m, learn_io_machine(joint, "M", common_params, mode=modes["M"]))):
        name = "female" if mach.role == "F" else "male"
        partner = alph["M" if mach.role == "F" else "F"]
        rare = set(mach.edges()) - set(cmach.edges())        # real arrows that are not in the common machine
        for tag, mm, rr in (("", mach, rare),) + ((("_common", cmach, set()),) if rare else ()):      # a common machine identical to the full one is not written twice
            base = os.path.join(out_dir, f"automaton_{name}_reactive{tag}")
            # probabilities (weighted.py): P(next | own last, partner input) per arrow
            w = WeightedIO(joint, mm.role, mm.triples, alph[mm.role], mm.mode)
            pr = w.arrow_probs()
            marg, tot = Counter(), Counter()
            for (a, i, b), c in w.cnt.items():
                marg[(a, b)] += c; tot[a] += c
            marg = {k: v / tot[k[0]] for k, v in marg.items()}
            open(base + ".dot", "w").write(io_dot(mm, partner, accept, rare=rr))
            rows = [[a if a is not NONE else None, i if i is not NONE else None, b, round(pr.get((a, i, b), 0.0), 4)]
                    for a, i, b in sorted(mm.triples, key=str)]
            json.dump({"role": mm.role, "rare_arrows": sorted([a, b] for a, b in rr),
                       "triples [own_last, partner_input, next, P(next | own_last, partner_input)]": rows}, open(base + ".json", "w"), indent=1)
            txt = [f"{name} reacting{' (common arrows only)' if tag else ''} ({mm.mode} partner input): {len(mm.edges())} own-behaviour arrows, {len(mm.triples)} (own, partner, next) triples"]
            for (a, b), ins in sorted(mm.edges().items()):
                txt.append(f"  {_letter(a)} -> {_letter(b)}  P={marg.get((a, b), 0):.2f}{'  [rare]' if (a, b) in rr else ''}  when partner's input is: " + ",".join(sorted(_letter(i) for i in ins if i is not NONE)))
            open(base + ".txt", "w").write("\n".join(txt))
            if shutil.which("dot"):
                subprocess.run(["dot", "-Tpng", "-Gdpi=110", base + ".dot", "-o", base + ".png"], check=False)
        info[name] = {**mach.checks, "triples": len(mach.triples), "arrows": len(mach.edges()),
                      "common_arrows": len(cmach.edges()), "rare_arrows": len(rare)}
    open(os.path.join(out_dir, "composition.txt"), "w").write(
        "Asynchronous input-coupled composition of automaton_female_reactive and automaton_male_reactive.\n"
        "Global state = (female's last behaviour, male's last behaviour). One animal acts per step; its step is\n"
        "licensed iff its own machine has the arrow (own last --[partner's last]--> next).\n"
        "Training data: %d courtship trials with both animals recorded (%d male traces, left and right; the female's events are in both traces of her trial); events in these traces: %d.\n"
        % (len({t.group for t in joint}), len(joint), sum(len(t) for t in joint)))
    return info
