"""L* must recover every regular language exactly, for all three counterexample rules."""
import itertools
import random

import pytest

from lfish.automata import DFA, equivalent
from lfish.lstar import LStar, CE_MODES


class ExactTeacher:
    """Perfect teacher backed by a known DFA; equivalence is exact (product BFS)."""
    def __init__(self, target: DFA):
        self.target = target
        self.mq = 0

    def membership(self, w):
        self.mq += 1
        return self.target.accepts(w)

    def equivalence(self, hyp):
        return equivalent(self.target, hyp)


def random_dfa(n, alphabet, rng, p_accept=0.4):
    delta = {(q, a): rng.randrange(n) for q in range(n) for a in alphabet}
    acc = [q for q in range(n) if rng.random() < p_accept] or [0]
    return DFA(alphabet, 0, delta, acc, n)


def ends_in_ab():
    t = {(0, "a"): 1, (0, "b"): 0, (1, "a"): 1, (1, "b"): 2, (2, "a"): 1, (2, "b"): 0}
    return DFA("ab", 0, t, [2], 3)


@pytest.mark.parametrize("mode", CE_MODES)
def test_ends_in_ab(mode):
    target = ends_in_ab()
    hyp = LStar("ab", ExactTeacher(target), ce_mode=mode).run()
    assert equivalent(target, hyp) is None
    assert hyp.minimized().n_states == 3


@pytest.mark.parametrize("mode", CE_MODES)
@pytest.mark.parametrize("seed", range(25))
def test_random_dfas_recovered_exactly(mode, seed):
    rng = random.Random(seed)
    n = rng.randint(1, 12)
    alphabet = ["a", "b", "c"][: rng.randint(2, 3)]
    target = random_dfa(n, alphabet, rng)
    hyp = LStar(alphabet, ExactTeacher(target), ce_mode=mode).run()
    assert equivalent(target, hyp) is None
    # L* returns the MINIMAL DFA: its state count equals the minimised target's
    assert hyp.minimized().n_states == target.minimized().n_states


@pytest.mark.parametrize("mode", CE_MODES)
def test_at_most_n_equivalence_queries(mode):
    """Angluin: every counterexample strictly grows the hypothesis, so an n-class target
    needs at most n equivalence queries (n-1 counterexamples and the final 'yes')."""
    rng = random.Random(7)
    for _ in range(30):
        target = random_dfa(rng.randint(2, 10), "ab", rng)
        learner = LStar("ab", ExactTeacher(target), ce_mode=mode)
        hyp = learner.run()
        sizes = [r["states"] for r in learner.rounds]
        assert learner.n_equivalence <= hyp.n_states
        assert sizes == sorted(sizes)


def test_closedness_and_consistency_hold_at_exit():
    target = ends_in_ab()
    learner = LStar("ab", ExactTeacher(target), ce_mode="angluin")
    learner.run()
    upper = {learner.row(s) for s in learner.S}
    assert all(learner.row(t) in upper for t in learner.lower())                  # closed
    for s1, s2 in itertools.combinations(learner.S, 2):
        if learner.row(s1) == learner.row(s2):
            for a in "ab":
                assert learner.row(s1 + (a,)) == learner.row(s2 + (a,))           # consistent


def test_membership_queries_are_cached():
    target = ends_in_ab()
    teacher = ExactTeacher(target)
    learner = LStar("ab", teacher, ce_mode="rs")
    learner.run()
    assert teacher.mq == learner.n_membership   # nothing asked twice
