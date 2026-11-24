from lfish.machines import build_three, project
from lfish.traces import Trace


def mk(seqs):
    return [Trace(f"t{i}", f"g{i}", "joint", tuple(s), tuple(range(len(s))), ()) for i, s in enumerate(seqs)]


def test_three_machines_one_state_per_keystroke():
    seqs = [["F:k1", "M:k2", "F:k1", "M:k3", "M:k2"]] * 4
    t = mk(seqs)
    three = build_three(t, dict(window=2, min_support=2, min_prob=0.0, rare_enrich=0.0))
    assert three["combined"]["dfa"].n_states - 1 == 3        # F:k1, M:k2, M:k3
    assert three["female"]["dfa"].n_states - 1 == 1
    assert three["male"]["dfa"].n_states - 1 == 2
    assert all(m["lstar_agrees"] for m in three.values())


def test_project_keeps_one_animal():
    p = project(mk([["F:k1", "M:k2", "F:k1", "M:k3"]]), "M")
    assert p[0].symbols == ("M:k2", "M:k3")


def test_unfold_is_lossless_and_one_state_per_key():
    from lfish.machines import learn_machine, unfold
    from lfish.automata import equivalent
    t = mk([["F:k1", "M:k2", "F:k1", "M:k3", "M:k2"]] * 4)
    m, res, teacher, learner = learn_machine(t, dict(window=2, min_support=2, min_prob=0.0, rare_enrich=0.0))
    assert equivalent(m.trimmed().minimized(), res.trimmed().minimized()) is None
    assert learner.n_membership > 0 and learner.n_equivalence >= 1      # L* really ran
