"""
alergia.py - Alergia (Carrasco & Oncina 1994): passive learning of a deterministic automaton
from positive examples only, by *statistical state merging*.  Used here as the cross-check
for L*, because it needs no teacher and tolerates noise by design.

Idea
  1. Build a prefix tree of all recordings, with a count on every node and edge.
  2. Walk the tree breadth-first.  For each "blue" state, try to merge it into an earlier
     "red" state.  Two states may merge if their futures are statistically
     indistinguishable: the probability of stopping, and of each next behaviour, differ by
     less than a Hoeffding bound, and the same holds for all their successors.
  3. A merge is folded to keep the automaton deterministic.  A state that merges with
     no red state is promoted to red.
  Fewer observations -> wider Hoeffding bound -> more merging, so rare, noisy branches are
  absorbed instead of creating states.

alpha is the test's confidence parameter: LARGER alpha -> tighter bound -> fewer merges ->
bigger automaton.
"""
from __future__ import annotations

import math
import sys
from typing import Dict, Iterable, List, Optional, Sequence

from lfish.automata import DFA, Symbol


class _Node:
    __slots__ = ("order", "n", "final", "kids", "cnt")

    def __init__(self, order: int):
        self.order = order
        self.n = 0                      # strings passing through or ending here
        self.final = 0                  # strings ending here
        self.kids: Dict[Symbol, "_Node"] = {}
        self.cnt: Dict[Symbol, int] = {}


def _build_pta(seqs: Iterable[Sequence[Symbol]]) -> _Node:
    root = _Node(0)
    k = 1
    for s in seqs:
        node = root
        node.n += 1
        for a in s:
            node.cnt[a] = node.cnt.get(a, 0) + 1
            child = node.kids.get(a)
            if child is None:
                child = node.kids[a] = _Node(k)
                k += 1
            child.n += 1
            node = child
        node.final += 1
    return root


class Alergia:
    def __init__(self, alphabet: Sequence[Symbol], alpha: float = 0.05, min_edge_count: int = 1,
                 min_edge_prob: float = 0.0):
        self.alphabet = tuple(alphabet)
        self.alpha = alpha
        self.min_edge_count = min_edge_count
        self.min_edge_prob = min_edge_prob
        self._c = math.sqrt(0.5 * math.log(2.0 / alpha))
        self.root: Optional[_Node] = None
        self.n_merges = 0

    def _different(self, n1: int, f1: int, n2: int, f2: int) -> bool:
        if n1 == 0 or n2 == 0:
            return False
        return abs(f1 / n1 - f2 / n2) > self._c * (1 / math.sqrt(n1) + 1 / math.sqrt(n2))

    def _compatible(self, a: _Node, b: _Node, seen: set) -> bool:
        stack = [(a, b)]
        while stack:
            x, y = stack.pop()
            if (id(x), id(y)) in seen:
                continue
            seen.add((id(x), id(y)))
            if self._different(x.n, x.final, y.n, y.final):
                return False
            for s in self.alphabet:
                cx, cy = x.cnt.get(s, 0), y.cnt.get(s, 0)
                if self._different(x.n, cx, y.n, cy):
                    return False
                if cx and cy:
                    stack.append((x.kids[s], y.kids[s]))
        return True

    def _fold(self, r: _Node, b: _Node) -> None:
        """Merge b's counts and futures into r, recursively keeping determinism."""
        stack = [(r, b)]
        while stack:
            x, y = stack.pop()
            if x is y:
                continue
            x.n += y.n
            x.final += y.final
            for s, cy in y.cnt.items():
                if s in x.kids:
                    x.cnt[s] += cy
                    stack.append((x.kids[s], y.kids[s]))
                else:
                    x.kids[s] = y.kids[s]
                    x.cnt[s] = cy

    def fit(self, seqs: Iterable[Sequence[Symbol]]) -> "Alergia":
        sys.setrecursionlimit(max(sys.getrecursionlimit(), 20000))
        root = _build_pta(seqs)
        red: List[_Node] = [root]
        red_ids = {id(root)}
        while True:
            blue = {}
            for r in red:
                for s, c in r.kids.items():
                    if id(c) not in red_ids:
                        blue[id(c)] = (c, r, s)
            if not blue:
                break
            c, parent, sym = min(blue.values(), key=lambda t: t[0].order)
            merged = False
            for r in red:
                if self._compatible(r, c, set()):
                    parent.kids[sym] = r
                    self._fold(r, c)
                    self.n_merges += 1
                    merged = True
                    break
            if not merged:
                red.append(c)
                red_ids.add(id(c))
        self.root = root
        return self

    def to_dfa(self) -> DFA:
        """Partial DFA over the learned states; edges seen fewer than min_edge_count times
        are dropped (noise).  Every state accepts (behaviour model, not a classifier)."""
        assert self.root is not None, "call fit first"
        ids: Dict[int, int] = {id(self.root): 0}
        order = [self.root]
        delta = {}
        i = 0
        while i < len(order):
            x = order[i]
            qi = ids[id(x)]
            out_total = sum(x.cnt.values()) or 1
            for s in self.alphabet:
                c = x.cnt.get(s, 0)
                if c >= self.min_edge_count and c / out_total >= self.min_edge_prob and s in x.kids:
                    y = x.kids[s]
                    if id(y) not in ids:
                        ids[id(y)] = len(ids)
                        order.append(y)
                    delta[(qi, s)] = ids[id(y)]
            i += 1
        self.state_counts = {ids[id(x)]: x.n for x in order}
        return DFA(self.alphabet, 0, delta, None, len(order))
