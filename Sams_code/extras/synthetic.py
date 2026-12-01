"""
synthetic.py - ground-truth benchmarks.  We invent an automaton, generate recordings from
it, corrupt them at the noise level measured from the replicate codings, and ask each
learner how well it gets the truth back.  Real data can't tell us that: nobody knows the
true stickleback automaton.
"""
from __future__ import annotations

import random
from typing import Dict, List, Sequence, Tuple

from lfish.automata import DFA
from lfish.traces import Trace


def random_behaviour_machine(n_states: int, alphabet: Sequence[str], branching: int = 2,
                             seed: int = 0) -> Dict[int, List[Tuple[str, int, float]]]:
    """Sparse stochastic machine: each state allows `branching` behaviours with random
    probabilities and sends each to a random state (so the structure is not trivially local)."""
    rng = random.Random(seed)
    m = {}
    for q in range(n_states):
        syms = rng.sample(list(alphabet), branching)
        w = [rng.random() + 0.3 for _ in syms]
        z = sum(w)
        m[q] = [(a, rng.randrange(n_states), x / z) for a, x in zip(syms, w)]
    return m


def true_dfa(machine, alphabet) -> DFA:
    delta = {(q, a): r for q, edges in machine.items() for a, r, _ in edges}
    return DFA(alphabet, 0, delta, None, len(machine))


def sample_traces(machine, n_traces: int, length: int, seed: int = 0, start_any: bool = True) -> List[Trace]:
    rng = random.Random(seed)
    out = []
    for i in range(n_traces):
        q = rng.randrange(len(machine)) if start_any else 0
        s = []
        for _ in range(length):
            r, acc = rng.random(), 0.0
            edges = machine[q]
            for a, nxt, p in edges:
                acc += p
                if r <= acc:
                    break
            s.append(a)
            q = nxt
        out.append(Trace(f"syn{i}", f"g{i}", "solo", tuple(s), tuple(range(len(s)))))
    return out


def corrupt(traces: Sequence[Trace], alphabet: Sequence[str], sub: float, dele: float, ins: float,
            seed: int = 0) -> List[Trace]:
    """Independent per-event substitution, deletion and insertion errors."""
    rng = random.Random(seed)
    out = []
    for t in traces:
        s = []
        for a in t.symbols:
            r = rng.random()
            if r < dele:
                continue
            if r < dele + sub:
                a = rng.choice(alphabet)
            s.append(a)
            if rng.random() < ins:
                s.append(rng.choice(alphabet))
        out.append(Trace(t.id, t.group, t.kind, tuple(s), tuple(range(len(s)))))
    return out
