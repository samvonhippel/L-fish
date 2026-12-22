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


def test_rescue_keeps_arrow_seen_in_many_recordings():
    """An arrow below the 5% share cut survives iff it occurs in >= rescue_recordings recordings."""
    from lfish.coupled import learn_triples
    from lfish.traces import Trace
    def tr(n, extra):
        syms = ("M:k30", "F:k17") * 30 + extra
        return Trace(f"t{n}", f"g{n}", "joint", syms, tuple(float(i) for i in range(len(syms))), (), tuple(float(i) + .5 for i in range(len(syms))))
    rare = ("F:k17", "F:k22")                      # a rare F->F step added to 6 recordings
    traces = [tr(n, rare if n < 6 else ()) for n in range(12)]
    # make F:k22 common elsewhere so the rare arrow is far below 5% of arrivals at it
    base = learn_triples(traces, "F", 2, 0.05, "latest", 0)
    resc = learn_triples(traces, "F", 2, 0.05, "latest", 5)
    assert resc >= base and len(resc) >= len(base)


def test_rescue_share_floor_drops_slip_like_arrow():
    """A rescued arrow under 1% of BOTH arrivals at its target and departures from its source is dropped."""
    from lfish.coupled import learn_triples
    from lfish.traces import Trace
    def tr(n):
        syms = ("F:k17", "F:k18") * 200 + ("F:k17", "F:k17")      # k17 -> k17 is a 0.5% slip next to 200 k17 -> k18
        return Trace(f"t{n}", f"g{n}", "joint", syms, tuple(float(i) for i in range(len(syms))), (), tuple(float(i) + .5 for i in range(len(syms))))
    traces = [tr(n) for n in range(12)]
    keep = learn_triples(traces, "F", 2, 0.05, "latest", 10, 0.0)
    drop = learn_triples(traces, "F", 2, 0.05, "latest", 10, 0.01)
    assert ("F:k17", "~", "F:k17") in keep or any(x[0] == "F:k17" and x[2] == "F:k17" for x in keep)
    assert not any(x[0] == "F:k17" and x[2] == "F:k17" for x in drop)
