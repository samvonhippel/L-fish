"""
automata.py - a small DFA toolkit shared by every learner in this package.

Symbols can be any hashable object (here: strings such as "M:k30").  Words are tuples.
A DFA may be *partial*: a missing transition means "this behaviour cannot happen here".
That is how the learners express "impossible" without a dead state.
"""
from __future__ import annotations

from collections import deque
from typing import Dict, Hashable, Iterable, List, Optional, Sequence, Set, Tuple

Symbol = Hashable
Word = Tuple[Symbol, ...]


# A (possibly partial) deterministic finite automaton.  delta maps (state, symbol) -> state.
# `accepting=None` means every state accepts, which is how we model 'any prefix of behaviour is
# fine' (the sheet's 'every state is initial/valid'); a real accepting set (e.g. mating) can be given.
class DFA:
    def __init__(self, alphabet: Sequence[Symbol], start: int,
                 delta: Dict[Tuple[int, Symbol], int], accepting: Optional[Iterable[int]] = None,
                 n_states: Optional[int] = None):
        self.alphabet: Tuple[Symbol, ...] = tuple(alphabet)
        self.start = start
        self.delta = dict(delta)
        states = {start} | {q for q, _ in self.delta} | set(self.delta.values())
        self.n_states = n_states if n_states is not None else (max(states) + 1)
        # accepting=None means "every state accepts" (factor/prefix-closed behaviour models)
        self.accepting: Set[int] = set(range(self.n_states)) if accepting is None else set(accepting)

    # -- running ----------------------------------------------------------
    def step(self, q: int, a: Symbol) -> Optional[int]:
        return self.delta.get((q, a))

    # Follow `word` from state q (default: start).  Returns the final state, or None as soon as a
    # transition is missing (the behaviour is 'impossible' in the model).
    def run(self, word: Iterable[Symbol], q: Optional[int] = None) -> Optional[int]:
        q = self.start if q is None else q
        for a in word:
            q = self.delta.get((q, a))
            if q is None:
                return None
        return q

    # A word is accepted iff it can be run to completion and ends in an accepting state.
    def accepts(self, word: Iterable[Symbol]) -> bool:
        q = self.run(word)
        return q is not None and q in self.accepting

    # -- structure --------------------------------------------------------
    def reachable(self) -> Set[int]:
        seen, todo = {self.start}, deque([self.start])
        while todo:
            q = todo.popleft()
            for a in self.alphabet:
                r = self.delta.get((q, a))
                if r is not None and r not in seen:
                    seen.add(r)
                    todo.append(r)
        return seen

    def live_states(self) -> Set[int]:
        """Reachable states from which some accepting state is reachable (drops the sink)."""
        reach = self.reachable()
        rev: Dict[int, Set[int]] = {}
        for (q, _), r in self.delta.items():
            if q in reach:
                rev.setdefault(r, set()).add(q)
        live, todo = set(), deque(q for q in reach if q in self.accepting)
        live.update(todo)
        while todo:
            r = todo.popleft()
            for q in rev.get(r, ()):
                if q not in live:
                    live.add(q)
                    todo.append(q)
        return live

    def trimmed(self) -> "DFA":
        """Partial DFA with only live states, renumbered from 0 (start = 0)."""
        live = sorted(self.live_states(), key=lambda q: (q != self.start, q))
        if self.start not in live:
            return DFA(self.alphabet, 0, {}, [], n_states=1)
        ren = {q: i for i, q in enumerate(live)}
        delta = {(ren[q], a): ren[r] for (q, a), r in self.delta.items() if q in ren and r in ren}
        return DFA(self.alphabet, 0, delta, [ren[q] for q in live if q in self.accepting], len(live))

    def minimized(self) -> "DFA":
        """Moore partition refinement on the live part (missing transitions = dead).
        Start with two blocks (accepting / not) plus a dead sink; repeatedly split blocks whose
        members send some symbol to different blocks; stop when nothing splits.  The blocks
        are the Myhill-Nerode classes, i.e. the states of the smallest equivalent DFA."""
        t = self.trimmed()
        n = t.n_states
        dead = n
        block = [1 if q in t.accepting else 0 for q in range(n)] + [2]
        while True:
            sig = {}
            new = []
            for q in range(n + 1):
                key = (block[q],) + tuple(
                    block[t.delta.get((q, a), dead)] if q != dead else block[dead] for a in t.alphabet)
                new.append(sig.setdefault(key, len(sig)))
            if len(sig) == len(set(block)):
                break
            block = new
        ren: Dict[int, int] = {}
        order = [t.start] + [q for q in range(n) if q != t.start]
        for q in order:
            ren.setdefault(block[q], len(ren))
        delta = {}
        for (q, a), r in t.delta.items():
            delta[(ren[block[q]], a)] = ren[block[r]]
        acc = {ren[block[q]] for q in range(n) if q in t.accepting}
        return DFA(t.alphabet, ren[block[t.start]], delta, acc, len(ren)).trimmed()

    def __len__(self) -> int:
        return len(self.live_states())

    # -- output -----------------------------------------------------------
    def describe(self, label=str) -> str:
        t = self.trimmed()
        lines = [f"DFA: {t.n_states} live states, start=q{t.start}, "
                 f"{len(t.accepting)} accepting"]
        for q in range(t.n_states):
            outs = ", ".join(f"{label(a)}->q{t.delta[(q, a)]}" for a in t.alphabet if (q, a) in t.delta)
            lines.append(f"  q{q}{'*' if q in t.accepting else ' '}: {outs}")
        return "\n".join(lines)

    # Graphviz text for the trimmed DFA (sink removed); accepting states drawn as double circles.
    def to_dot(self, label=str, weights: Optional[Dict[Tuple[int, Symbol], float]] = None) -> str:
        t = self.trimmed()
        out = ["digraph DFA {", "  rankdir=LR;", "  node [shape=circle];", "  __s [shape=point];"]
        for q in range(t.n_states):
            if q in t.accepting and len(t.accepting) < t.n_states:
                out.append(f'  q{q} [shape=doublecircle];')
        out.append(f"  __s -> q{t.start};")
        for (q, a), r in sorted(t.delta.items(), key=lambda kv: (kv[0][0], str(kv[0][1]))):
            out.append(f'  q{q} -> q{r} [label="{label(a)}"];')
        out.append("}")
        return "\n".join(out)

    # Machine-readable dump of the trimmed DFA (alphabet, start, accepting, transitions).
    def to_json(self) -> dict:
        t = self.trimmed()
        return {"alphabet": [str(a) for a in t.alphabet], "start": t.start,
                "n_states": t.n_states, "accepting": sorted(t.accepting),
                "transitions": [[q, str(a), r] for (q, a), r in sorted(t.delta.items(), key=str)]}


def equivalent(d1: DFA, d2: DFA) -> Optional[Word]:
    """None if the two DFAs accept the same language, else a shortest distinguishing word."""
    alphabet = d1.alphabet
    start = (d1.start, d2.start)
    seen = {start: ()}
    todo = deque([start])
    while todo:
        p, q = todo.popleft()
        a1 = p is not None and p in d1.accepting
        a2 = q is not None and q in d2.accepting
        if a1 != a2:
            return seen[(p, q)]
        for a in alphabet:
            nxt = (d1.delta.get((p, a)) if p is not None else None,
                   d2.delta.get((q, a)) if q is not None else None)
            if nxt not in seen:
                seen[nxt] = seen[(p, q)] + (a,)
                todo.append(nxt)
    return None


def explained_fraction(dfa: DFA, seq: Sequence[Symbol], any_start: bool = True,
                       return_skips: bool = False):
    """Fraction of events in `seq` that `dfa` can account for.

    Dynamic programme over (position, state).  Reading a symbol along an existing transition
    is free.  A symbol with no transition is *skipped* at cost 1 (it is unexplained, e.g. a
    coding error or a behaviour the model has never seen) and afterwards the animal may be in
    any state, because a recording can resume anywhere ("every state is initial").
    With any_start=False the recording must begin in the start state.
    Returns 1 - skips/len(seq)  (1.0 for an empty sequence).
    """
    # DP over (position, state): cur[q] = fewest skipped events so far if the animal is in q.
    # Following an arrow is free; an event with no arrow is "unexplained" (observer error or
    # a behaviour the model never saw) and costs 1, after which we may resume in ANY state
    # ("every state is initial").  This makes scoring robust to isolated coding noise.
    t = dfa.trimmed()
    n = t.n_states
    if not seq:
        return (1.0, 0) if return_skips else 1.0
    INF = len(seq) + 1
    cur = [0] * n if any_start else [INF] * n
    if not any_start:
        cur[t.start] = 0
    for a in seq:
        nxt = [INF] * n
        best = min(cur)
        for q in range(n):
            c = cur[q]
            if c >= INF:
                continue
            r = t.delta.get((q, a))
            if r is not None and c < nxt[r]:
                nxt[r] = c
        # skip this symbol: from the cheapest state, land anywhere
        skip = best + 1
        for q in range(n):
            if skip < nxt[q]:
                nxt[q] = skip
        cur = nxt
    skips = min(cur)
    frac = 1.0 - skips / len(seq)
    return (frac, skips) if return_skips else frac
