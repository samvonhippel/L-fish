"""
weighted.py - put PROBABILITIES on the learned arrows, so a machine can be scored by cross-entropy.

An acceptor only says "this arrow is allowed".  To compare it fairly with a statistical baseline
(order-k Markov chain) we need P(next b | own last a, partner input i).  Here:
  * the allowed arrows come from the usual noise rule (learn_triples);
  * probability mass is the arrow's relative frequency among the allowed arrows of that context
    (a, i), times (1 - eps);
  * eps = the share of training events that the pruning removed (the "noise" mass), spread evenly
    over the symbols that are NOT allowed in that context, so a held-out event that uses a pruned
    arrow is penalised but never gets probability 0.
cross_entropy() = mean -ln P over held-out events (nats per event; lower is better).
Baselines use the same data and the same kind of smoothing, so the comparison is like for like.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Dict, Sequence, Set

from .coupled import NONE, io_events
from .traces import Trace


class WeightedIO:
    def __init__(self, traces: Sequence[Trace], role: str, triples: Set[tuple], alphabet: Sequence[str], mode: str = "latest"):
        self.alphabet, self.triples, self.role, self.mode = tuple(alphabet), set(triples), role, mode
        self.cnt = Counter()
        n = out = 0
        for t in traces:
            for a, i, b in io_events(t, role, mode):
                if a is NONE:
                    continue
                n += 1
                if (a, i, b) in self.triples:
                    self.cnt[(a, i, b)] += 1
                else:
                    out += 1
        self.eps = max(out / n, 1e-3) if n else 0.5          # noise mass removed by pruning
        self.tot = Counter()
        for (a, i, b), c in self.cnt.items():
            self.tot[(a, i)] += c

    def prob(self, a, i, b) -> float:
        allowed = [x for x in self.alphabet if (a, i, x) in self.cnt]
        if not allowed:
            return 1.0 / len(self.alphabet)                      # context never seen: uniform
        if (a, i, b) in self.cnt:
            return (1 - self.eps) * self.cnt[(a, i, b)] / self.tot[(a, i)]
        return self.eps / max(1, len(self.alphabet) - len(allowed))

    def arrow_probs(self) -> Dict[tuple, float]:
        """P(b | a, i) for every allowed arrow (for the .json / .txt output)."""
        return {k: self.prob(*k) for k in self.cnt}


def cross_entropy(model, traces: Sequence[Trace], role: str, mode: str = "latest") -> float:
    """Mean -ln P(next | context) over the held-out events of `role` (first events skipped)."""
    s = n = 0
    for t in traces:
        for a, i, b in io_events(t, role, mode):
            if a is NONE:
                continue
            s -= math.log(model.prob(a, i, b)); n += 1
    return s / n if n else float("nan")


class Markov:
    """Order-k Markov chain over the animal's OWN behaviour sequence (partner ignored), interpolated
    with lower orders (Jelinek-Mercer, weight lam on the longer context's evidence)."""

    def __init__(self, traces: Sequence[Trace], role: str, k: int, alphabet: Sequence[str], lam: float = 5.0):
        self.k, self.alphabet, self.lam = k, tuple(alphabet), lam
        self.c = [defaultdict(Counter) for _ in range(k + 1)]
        for t in traces:
            seq = [s for s in t.symbols if s[0] == role]
            for n, b in enumerate(seq):
                for j in range(k + 1):
                    if n - j >= 0:
                        self.c[j][tuple(seq[n - j:n])][b] += 1

    def p(self, ctx: tuple, b) -> float:
        pr = 1.0 / len(self.alphabet)
        for j in range(0, self.k + 1):
            h = ctx[len(ctx) - j:] if j else ()
            if len(h) < j:
                break
            cn = self.c[j].get(h)
            if cn:
                tot = sum(cn.values())
                pr = (cn[b] + self.lam * pr) / (tot + self.lam)
        return pr


def markov_cross_entropy(model: Markov, traces: Sequence[Trace], role: str) -> float:
    s = n = 0
    for t in traces:
        seq = [x for x in t.symbols if x[0] == role]
        for m in range(1, len(seq)):                       # skip the first event, like the machine
            s -= math.log(model.p(tuple(seq[max(0, m - model.k):m]), seq[m])); n += 1
    return s / n if n else float("nan")
