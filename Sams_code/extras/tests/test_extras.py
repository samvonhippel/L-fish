import random

from extras.alergia import Alergia
from lfish.automata import explained_fraction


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




import os
import pytest
from lfish.cpr import load_unique_sessions
from extras.noise import align, replicate_noise

ROOT = os.path.join(os.path.dirname(__file__), "..", "..", "..")
data = pytest.mark.skipif(len(__import__("lfish.cpr").cpr.find_cpr_files(ROOT)) < 800, reason="CPR files not found")

@data
def test_replicate_codings_disagree_a_lot():
    sessions, _ = load_unique_sessions(ROOT)
    res = replicate_noise(sessions)
    assert len(res) == 4
    assert all(0.25 < r["disagreement"] < 0.6 for r in res)       # the noise level the design must survive


def test_align_counts():
    ops = align(list("abcd"), list("abxd"))
    assert ops["substitution"] == 1 and ops["match"] == 3
    ops = align(list("abc"), list("ac"))
    assert ops["deletion"] == 1
