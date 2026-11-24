import random

import pytest

from lfish.alergia import Alergia
from lfish.automata import DFA, equivalent, explained_fraction
from lfish.lstar import LStar
from lfish.teachers import WindowTeacher
from lfish.traces import Trace


def mk(seqs):
    return [Trace(f"t{i}", f"g{i}", "solo", tuple(s), tuple(range(len(s)))) for i, s in enumerate(seqs)]


# ---- a ground-truth stochastic automaton to sample from ---------------------------------
# 3 states.  A: after 'x' go to B; B: after 'y' go to C; C: after 'z' back to A.  Loops allowed.
GT = {0: [("x", 1, .7), ("w", 0, .3)], 1: [("y", 2, .8), ("x", 1, .2)], 2: [("z", 0, 1.0)]}


def sample(rng, n_seq, length):
    out = []
    for _ in range(n_seq):
        q, s = rng.choice([0, 1, 2]), []
        for _ in range(length):
            r, acc = rng.random(), 0
            for sym, nxt, p in GT[q]:
                acc += p
                if r <= acc:
                    s.append(sym)
                    q = nxt
                    break
        out.append(s)
    return out


def test_alergia_recovers_ground_truth_size():
    rng = random.Random(1)
    seqs = sample(rng, 60, 60)
    dfa = Alergia("xyzw", alpha=0.05).fit(seqs).to_dfa()
    # the true machine has 3 states; because a recording may begin in ANY state the learner
    # also needs one start-up state that allows every first behaviour -> exactly 4
    assert dfa.minimized().n_states == 4
    # and it must explain fresh data from the same source
    test = sample(random.Random(2), 20, 60)
    assert sum(explained_fraction(dfa, s) for s in test) / len(test) > 0.97


def test_alergia_absorbs_rare_noise():
    rng = random.Random(3)
    seqs = sample(rng, 80, 60)
    noisy = []
    for s in seqs:                                 # 2% random substitutions
        s = list(s)
        for i in range(len(s)):
            if rng.random() < 0.02:
                s[i] = rng.choice("xyzw")
        noisy.append(s)
    clean = Alergia("xyzw", 0.05).fit(seqs).to_dfa().minimized().n_states
    dirty = Alergia("xyzw", 0.05).fit(noisy).to_dfa().minimized().n_states
    assert dirty <= clean * 4                      # noise must not explode the model


def test_window_teacher_filters_rare_patterns():
    traces = mk([list("abababab"), list("abababab"), list("abcab")])   # 'c' occurs in one trace
    t = WindowTeacher(traces, "abc", window=2, min_support=2)
    assert t.possible(tuple("abab"))
    assert not t.possible(tuple("bc"))             # seen once -> treated as noise
    assert t.possible(())
    t1 = WindowTeacher(traces, "abc", window=2, min_support=1)
    assert t1.possible(tuple("bc"))


def test_window_language_is_substring_closed():
    rng = random.Random(0)
    traces = mk(sample(rng, 30, 40))
    t = WindowTeacher(traces, "xyzw", window=3, min_support=2)
    for _ in range(300):
        w = tuple(rng.choice("xyzw") for _ in range(rng.randint(1, 8)))
        if t.possible(w):
            for i in range(len(w)):
                for j in range(i, len(w) + 1):
                    assert t.possible(w[i:j])


@pytest.mark.parametrize("mode", ["angluin", "mp", "rs"])
def test_lstar_with_window_teacher_learns_consistent_model(mode):
    rng = random.Random(5)
    traces = mk(sample(rng, 40, 50))
    teacher = WindowTeacher(traces, "xyzw", window=3, min_support=2, seed=1)
    hyp = LStar("xyzw", teacher, ce_mode=mode).run()
    assert len(hyp.live_states()) == 4           # 3 true states + the unknown-start state
    # the hypothesis must agree with the teacher on every supported block and on random words
    assert all(hyp.accepts(g) for g in teacher.supported)
    for _ in range(500):
        w = tuple(rng.choice("xyzw") for _ in range(rng.randint(0, 9)))
        assert hyp.accepts(w) == teacher.possible(w)
    # and it must be minimal: re-minimising cannot shrink it
    assert hyp.minimized().n_states == hyp.trimmed().minimized().n_states <= hyp.n_states


def test_explained_fraction_basics():
    # one-state universal automaton explains everything; chain automaton only its own pattern
    uni = DFA("ab", 0, {(0, "a"): 0, (0, "b"): 0}, None, 1)
    chain = DFA("ab", 0, {(0, "a"): 1, (1, "b"): 0}, None, 2)
    assert explained_fraction(uni, list("abbaab")) == 1.0
    assert explained_fraction(chain, list("ababab")) == 1.0
    assert explained_fraction(chain, list("aabb"), any_start=False) < 1.0
    assert explained_fraction(chain, []) == 1.0
