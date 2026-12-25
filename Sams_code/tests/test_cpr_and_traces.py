"""Tests that pin down what we learned about the data.  They read the real .CPR files, so
they double as a regression check: if someone changes the parser or the repo, the audit
numbers in the docs stop being true and these fail."""
import os

import pytest

from lfish.cpr import load_unique_sessions, parse_cpr_text, find_cpr_files
from lfish.traces import build_traces, split_by_group, repertoire

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
HAVE_DATA = len(find_cpr_files(ROOT)) > 800
data = pytest.mark.skipif(not HAVE_DATA, reason="CPR files not found next to Sams_code")


def test_parse_standard_layout_with_wrapped_numbers():
    text = ('"tank 1, female 1, 6-4-93, 1045-1115"\r\nTIME=          10 \r\n17.00      4\r\n'
            ' 2555 -2602  5376\r\n-5385  0  0  0 \r\n21.00      2\r\n 287 -294  0  0\r\n')
    s = parse_cpr_text(text)
    assert s.ticks_per_second == 10
    assert [(i.key, i.start, i.end) for i in s.intervals] == [("k17", 2555, 2602), ("k17", 5376, 5385), ("k21", 287, 294)]
    assert s.warnings == []
    assert s.meta["tank"] == "1" and s.meta["female"] == "1"


def test_parse_alternate_layout_matches_standard():
    alt = '"h"\nTIME= 10\n 350+50\n 359-50\n 423+50\n 445-50\n'
    std = '"h"\nTIME= 10\n50.00 4\n 350 -359 423 -445\n'
    a, b = parse_cpr_text(alt), parse_cpr_text(std)
    assert sorted(a.intervals, key=lambda i: i.start) == sorted(b.intervals, key=lambda i: i.start)
    assert a.content_hash == b.content_hash


@data
def test_audit_numbers():
    sessions, dups = load_unique_sessions(ROOT)
    assert len(find_cpr_files(ROOT)) == 877
    assert len(sessions) == 330                       # 546 files are copies of other files
    assert sum(len(v) for v in dups.values()) == 877 - 330
    assert all(s.warnings == [] for s in sessions)
    assert all(s.ticks_per_second == 10 for s in sessions)
    assert sum(1 for s in sessions if s.phase == "PARENT") == 207
    assert sum(1 for s in sessions if s.phase == "COURT") == 93
    assert sum(1 for s in sessions if s.phase == "PCOURT") == 30


@data
def test_behaviours_never_overlap_within_a_file():
    """Establishes 'one animal per file': two different behaviours are never active at once."""
    sessions, _ = load_unique_sessions(ROOT)
    for s in sessions:
        iv = sorted(s.intervals, key=lambda i: (i.start, i.end))
        for a, b in zip(iv, iv[1:]):
            assert not (b.start < a.end and a.key != b.key), s.path


@data
def test_traces_pair_female_and_male_files_and_split_without_leakage():
    sessions, _ = load_unique_sessions(ROOT)
    traces, rep = build_traces(sessions)
    joint = [t for t in traces if t.kind == "joint"]
    assert len(joint) == 60                                       # 30 trials x (left, right) male
    assert all(any(a.startswith("F:") for a in t.symbols) and any(a.startswith("M:") for a in t.symbols) for t in joint)
    assert all(list(t.times) == sorted(t.times) for t in traces)  # interleaved by onset time
    assert set(rep.male_without_female_file) == {"FL62151.CPR", "FVH2-16R.CPR", "FVHR151S.CPR"}
    assert set(rep.recoded_sessions) == {"FVHR151S.CPR", "LT1D1#2.CPR", "LT1D2#2.CPR", "RT1D1#2.CPR"}   # headers say "2nd time coding" / "second coding"
    tr, te = split_by_group(traces, 0.25, seed=3)
    assert not ({t.group for t in tr} & {t.group for t in te})
    assert repertoire(sessions)["F"] == {"k17", "k18", "k21", "k22", "k23"}


def test_control_keys_and_names():
    """Space bar (56), Shift R (53) and Shift L (41) are coding-control keys, never behaviours; every behaviour in the
    key list of Dr. von Hippel's e-mail has a name, and Z, C, X and M are named."""
    from types import SimpleNamespace
    from lfish.cpr import Interval
    from lfish.machines import BEHAVIOUR_NAMES, KEY_LETTERS
    from lfish.traces import CONTROL_KEYS, BuildReport, _events
    assert {"k56", "k53", "k41"} == set(CONTROL_KEYS)
    ivs = [Interval("k17", 10, 20), Interval("k56", 25, 26), Interval("k53", 27, 28), Interval("k21", 30, 40)]
    sess = SimpleNamespace(intervals=ivs, ticks_per_second=10)
    rep = BuildReport()
    ev = _events(sess, "F", {"k17", "k21", "k56", "k53"}, 0.0, rep)
    assert [e[1] for e in ev] == ["F:k17", "F:k21"] and rep.dropped_off_repertoire[("F", "k56")] == 1
    assert BEHAVIOUR_NAMES["Z"] == "dig" and BEHAVIOUR_NAMES["C"] == "bring material"
    assert BEHAVIOUR_NAMES["X"] == "place material" and BEHAVIOUR_NAMES["M"] == "chase" and BEHAVIOUR_NAMES["B"] == "bite"
    assert all(v in BEHAVIOUR_NAMES for v in KEY_LETTERS.values())


def test_self_loops_are_folded_per_animal_and_bout_end_is_extended():
    """Same key twice in a row for one animal = one bout, even with the other animal's press in between; no a->a is left."""
    from lfish.traces import BuildReport, collapse_per_animal
    ev = [(0, "M:k30", 1), (2, "M:k30", 3), (4, "F:k17", 5), (6, "M:k30", 7), (8, "M:k31", 9), (10, "F:k17", 11), (12, "F:k18", 13)]
    rep = BuildReport()
    out = collapse_per_animal(ev, rep)
    assert out == [(0, "M:k30", 7), (4, "F:k17", 11), (8, "M:k31", 9), (12, "F:k18", 13)]
    assert rep.collapsed_repeats == 3


def test_replicate_detector_finds_the_same_tape_coded_twice_with_a_clock_shift():
    """Two codings of one tape (same key presses, clock shifted 7 s, a few observer differences) are
    paired; an unrelated random session is not."""
    import random
    from types import SimpleNamespace as NS
    from lfish.replicates import find_replicates
    rng = random.Random(1)
    def sess(name, starts, keys):
        return NS(name=name, header="male", meta={"male_side": "left"}, phase="PARENT", ticks_per_second=10,
                  intervals=[NS(key=k, start=int(10 * t), end=int(10 * t) + 3) for t, k in zip(starts, keys)])
    t0 = sorted(rng.uniform(0, 1700) for _ in range(120)); k0 = [rng.choice(["k30", "k31", "k32", "k43"]) for _ in t0]
    twice = [(t + 7 + rng.uniform(-0.3, 0.3), k if rng.random() > 0.1 else "k44") for t, k in zip(t0, k0)]
    t2, k2 = zip(*twice)
    other = sorted(rng.uniform(0, 1700) for _ in range(125)); ko = [rng.choice(["k30", "k31", "k32", "k43"]) for _ in other]
    pairs = find_replicates([sess("A", t0, k0), sess("B", t2, k2), sess("C", other, ko)])
    assert [(r["a"], r["b"]) for r in pairs] == [("A", "B")]
    assert abs(pairs[0]["clock_offset_s"] - 7) <= 1.5
