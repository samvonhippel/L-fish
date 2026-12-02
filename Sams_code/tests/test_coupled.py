import random

from lfish.automata import equivalent
from lfish.coupled import Composition, IOTeacher, io_events, learn_io_machine, reference_dfa
from lfish.traces import Trace


def reactive_traces(n=30, length=40, seed=0):
    """The male's behaviour is a function of the female's latest behaviour; the female acts at random."""
    rng = random.Random(seed)
    out = []
    for k in range(n):
        syms = []
        for _ in range(length):
            f = rng.choice(["F:k1", "F:k2"])
            syms += [f, "M:k3" if f == "F:k1" else "M:k4"]
        out.append(Trace(f"t{k}", f"g{k}", "joint", tuple(syms), tuple(range(len(syms)))))
    return out


def test_io_events_latch_the_partners_latest_behaviour():
    t = Trace("t", "g", "joint", ("F:k1", "M:k3", "M:k4", "F:k2"), (0, 1, 2, 3))
    assert list(io_events(t, "M")) == [(None, "F:k1", "M:k3"), ("M:k3", "F:k1", "M:k4")]
    assert list(io_events(t, "F")) == [(None, None, "F:k1"), ("F:k1", "M:k4", "F:k2")]


def test_reactive_machine_learns_the_input_dependence_with_lstar():
    tr = reactive_traces()
    male = learn_io_machine(tr, "M")
    assert male.checks["lstar_agrees"] and male.checks["unfold_lossless"]
    # M:k3 is licensed only while the female's latest behaviour is F:k1, whatever the male did before
    for own in ("M:k3", "M:k4"):
        assert male.licensed(own, "F:k1", "M:k3") and not male.licensed(own, "F:k2", "M:k3")
        assert male.licensed(own, "F:k2", "M:k4") and not male.licensed(own, "F:k1", "M:k4")


def test_composition_accepts_coupled_behaviour_and_rejects_violations():
    tr = reactive_traces()
    comp = Composition(learn_io_machine(tr, "F"), learn_io_machine(tr, "M"))
    good = ["F:k1", "M:k3", "F:k2", "M:k4", "F:k2", "M:k4"]
    assert comp.explained_fraction(good) == 1.0
    bad = ["F:k1", "M:k3", "F:k2", "M:k3"]                 # male reacts the wrong way
    assert comp.licensed(bad) == [True, True, True, False]


def test_input_blind_composition_could_not_tell_the_difference():
    """Why coupling matters: an independent (own-order only) model of the male sees k3/k4 as free choices."""
    tr = reactive_traces()
    male_only = [Trace(t.id, t.group, "solo", tuple(s for s in t.symbols if s[0] == "M"), ()) for t in tr]
    from lfish.teachers import WindowTeacher
    allowed = WindowTeacher(male_only, ("M:k3", "M:k4"), window=2, min_support=2, min_prob=0.08, share="to").allowed
    assert ("M:k3", "M:k3") in allowed and ("M:k4", "M:k3") in allowed   # any order of k3/k4 looks fine


def test_ongoing_mode_uses_end_times_and_idle():
    # male acts at t=5; the female's F:k1 (0-2) is over by then, F:k2 (4-9) is still in progress
    t = Trace("t", "g", "joint", ("F:k1", "F:k2", "M:k3", "M:k3"), (0, 4, 5, 12), (), (2, 9, 6, 13))
    assert [i for _, i, _ in io_events(t, "M", "ongoing")] == ["F:k2", "~"]
    assert [i for _, i, _ in io_events(t, "M", "latest")] == ["F:k2", "F:k2"]
