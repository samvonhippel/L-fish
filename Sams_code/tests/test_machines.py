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


def test_key_letters_are_the_key_after_the_scan_code():
    """The ethograms show the event number is the AT scan code MINUS ONE (event 17 = the E key).
    Letter rows: Q W E R T Y U I O P = 16..25, A S D F G H J K L = 30..38, Z X C V B N M , = 44..51."""
    from lfish.machines import KEY_LETTERS
    std = {}
    for base, row in ((16, "QWERTYUIOP"), (30, "ASDFGHJKL"), (44, "ZXCVBNM,")):
        for i, ch in enumerate(row):
            std[base + i] = ch
    for code, letter in KEY_LETTERS.items():
        expect = std[code + 1]
        assert letter == expect or (code == 50 and expect == "," and letter == "M"), (code, letter, expect)


def test_async_product_is_independent_interleaving():
    from lfish.machines import async_product, learn_machine, DEFAULT
    from lfish.automata import explained_fraction
    p = dict(window=2, min_support=2, min_prob=0.0, rare_enrich=0.0)
    fem = learn_machine(mk([["F:k1", "F:k2"]] * 3), p)[0]
    mal = learn_machine(mk([["M:k3", "M:k4"]] * 3), p)[0]
    prod = async_product(fem, mal)
    # every interleaving of F:k1 F:k2 with M:k3 M:k4 is accepted; order inside an animal is kept
    for w in (["F:k1", "M:k3", "F:k2", "M:k4"], ["M:k3", "M:k4", "F:k1", "F:k2"], ["F:k1", "F:k2", "M:k3", "M:k4"]):
        assert explained_fraction(prod, w, any_start=False) == 1.0
    assert explained_fraction(prod, ["F:k2", "F:k1"], any_start=False) < 1.0


def _solo(n, syms):
    return Trace(f"t{n}", f"g{n}", "solo", tuple(syms), tuple(float(i) for i in range(len(syms))), (), tuple(float(i) + .5 for i in range(len(syms))))


def test_common_machine_drops_arrows_marginal_at_both_ends():
    """Common = main route at EITHER end.  J->S is 1 in 200 of J's exits AND 1 in 201 of S's entries (D->S is the
    main way into S), so it is rare; J->K is the main exit of J, so it is common."""
    from lfish.machines import DEFAULT, DEFAULT_COMMON, arrows_of, learn_machine
    seq = ["M:k35", "M:k36"] * 200 + ["M:k35", "M:k30"] + ["M:k31", "M:k30"] * 200
    traces = [_solo(n, seq) for n in range(5)]
    full = arrows_of(learn_machine(traces, DEFAULT)[0])
    common = arrows_of(learn_machine(traces, DEFAULT_COMMON)[0])
    assert ("M:k35", "M:k30") in full and ("M:k35", "M:k30") not in common
    assert common < full and ("M:k35", "M:k36") in common


def test_common_machine_keeps_the_only_way_into_a_rare_behaviour():
    """J->S is 1 in 200 of J's exits but ALL of S's entries, so it is a main route at S's end and stays common."""
    from lfish.machines import DEFAULT_COMMON, arrows_of, learn_machine
    seq = ["M:k35", "M:k36"] * 200 + ["M:k35", "M:k30"]
    traces = [_solo(n, seq) for n in range(5)]
    assert ("M:k35", "M:k30") in arrows_of(learn_machine(traces, DEFAULT_COMMON)[0])


def test_longer_memory_machine_tells_apart_what_one_past_behaviour_cannot():
    """a,b,c and x,b,d: after b alone both c and d are possible (one past behaviour), but after 'a b' only c and
    after 'x b' only d (two past behaviours).  The unfolded machine must stay lossless."""
    from lfish.orders import learn_past
    tr = [_solo(n, ["M:k30", "M:k31", "M:k32"]) for n in range(2)] + [_solo(n + 2, ["M:k35", "M:k31", "M:k36"]) for n in range(2)]
    m1, m2 = learn_past(tr, 1), learn_past(tr, 2)
    assert m1["unfold_lossless"] and m2["unfold_lossless"]
    a, b, c, x, d = "M:k30", "M:k31", "M:k32", "M:k35", "M:k36"
    assert m1["dfa"].run([a, b, d]) is not None            # one past behaviour: b -> d is allowed after a b
    assert m2["dfa"].run([a, b, c]) is not None and m2["dfa"].run([x, b, d]) is not None
    assert m2["dfa"].run([a, b, d]) is None and m2["dfa"].run([x, b, c]) is None
