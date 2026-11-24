"""Tests that pin down what we learned about the data.  They read the real .CPR files, so
they double as a regression check: if someone changes the parser or the repo, the audit
numbers in the docs stop being true and these fail."""
import os

import pytest

from lfish.cpr import load_unique_sessions, parse_cpr_text, find_cpr_files
from lfish.noise import align, replicate_noise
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
    assert set(rep.replicate_sessions) == {"FL62151.CPR", "FVH2-16R.CPR", "FVHR151S.CPR"}
    tr, te = split_by_group(traces, 0.25, seed=3)
    assert not ({t.group for t in tr} & {t.group for t in te})
    assert repertoire(sessions)["F"] == {"k17", "k18", "k21", "k22", "k23"}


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
