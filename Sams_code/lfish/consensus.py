"""
consensus.py - an "average" state machine from repeated 5% hold-out resamples.

Idea (co-author's suggestion; this is bagging / stability selection for automata):
  1. repeat R times (default 40): hold out 10% of the courtship TRIALS at random and learn each animal's
     arrows (own last a, partner input i, next b) from the remaining 95% with the usual noise rule;
  2. an arrow's VOTE = the fraction of the R resamples that learned it;
  3. the consensus machine keeps the arrows whose vote >= `threshold` (default 0.5 = majority),
     then goes through the SAME L* + unfold step as every other machine.
Averaging the DFAs themselves is not well defined (states do not line up between runs), but with
one state per keystroke the natural common currency is the ARROW, so we average arrows.
The vote of every arrow is returned too and drawn as its thickness, so unstable arrows are visible.
"""
from __future__ import annotations

import random
from collections import Counter
from typing import Dict, Sequence

from .coupled import (DEFAULT_IO, DEFAULT_MODES, Composition, IOMachine, NONE, learn_triples,
                      machine_from_triples)
from .traces import Trace, split_by_group


def arrow_votes(traces: Sequence[Trace], role: str, repeats: int = 40, holdout: float = 0.10,
                params: dict = DEFAULT_IO, mode: str = "latest", seed: int = 0) -> Dict[tuple, float]:
    """Fraction of resamples (each leaving out `holdout` of the trials) that learned each arrow."""
    c = Counter()
    for r in range(repeats):
        train, _ = split_by_group(traces, holdout, seed * 100_003 + r)
        for x in learn_triples(train, role, params["min_support"], params["min_prob"], mode, params.get("rescue_recordings", 0), params.get("rescue_min_share", 0.0), params.get("either_node", False), params.get("cover", 1.0)):
            c[x] += 1
    return {x: n / repeats for x, n in c.items()}


def consensus_machine(traces: Sequence[Trace], role: str, repeats: int = 40, holdout: float = 0.10,
                      threshold: float = 0.5, params: dict = DEFAULT_IO, mode: str = "latest", seed: int = 0):
    """(IOMachine over the arrows with vote >= threshold, all votes)."""
    votes = arrow_votes(traces, role, repeats, holdout, params, mode, seed)
    keep = {x for x, v in votes.items() if v >= threshold}
    return machine_from_triples(keep, role, seed, mode), votes


def build_consensus(traces: Sequence[Trace], repeats: int = 40, holdout: float = 0.10, threshold: float = 0.5,
                    params: dict = DEFAULT_IO, modes: dict = DEFAULT_MODES):
    """Consensus female + male machines (from joint trials) and their composition."""
    joint = [t for t in traces if t.kind == "joint"]
    out = {r: consensus_machine(joint, r, repeats, holdout, threshold, params, modes[r]) for r in "FM"}
    return out["F"][0], out["M"][0], Composition(out["F"][0], out["M"][0]), {r: out[r][1] for r in "FM"}
