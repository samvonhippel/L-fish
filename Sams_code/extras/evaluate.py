"""
evaluate.py - one scoring recipe for every learner, so they can be compared fairly.

The sheet asks for "the smallest DFA that explains as many behaviours as possible".  Read
literally that has a trivial answer: ONE state with a loop on every behaviour explains
everything.  So we add the missing half of the objective - the model must NOT explain
sequences that are not behaviour.  We have no recorded negatives, so we make surrogate
ones: each held-out sequence with its events SHUFFLED (same behaviours, same frequencies,
order destroyed).  Per model we report, on held-out traces only:

    coverage   events explained in the real held-out sequences        (higher = better)
    shuffled   events explained in the shuffled copies                (lower  = better)
    lift       coverage - shuffled                                   (the number that matters)
    states     live states after minimisation                         (lower  = simpler)

A model with lift ~ 0 is not saying anything about behaviour, however small it is.
"""
from __future__ import annotations

import random
from typing import Dict, Sequence

from lfish.automata import DFA, explained_fraction
from lfish.traces import Trace


def score(dfa: DFA, test: Sequence[Trace], seed: int = 0, n_shuffles: int = 3) -> Dict[str, float]:
    rng = random.Random(seed)
    ev = real = shuf = 0
    for t in test:
        s = list(t.symbols)
        n = len(s)
        _, skips = explained_fraction(dfa, s, any_start=True, return_skips=True)
        real += n - skips
        ev += n
        for _ in range(n_shuffles):
            rng.shuffle(s)
            _, sk = explained_fraction(dfa, s, any_start=True, return_skips=True)
            shuf += (n - sk) / n_shuffles
    cov, sh = (real / ev, shuf / ev) if ev else (0.0, 0.0)
    return {"states": float(dfa.minimized().n_states), "coverage": cov, "shuffled": sh, "lift": cov - sh}
