"""
cpr.py - strict loader for BEAST event-recorder (.CPR) files.

File layout (verified against all 877 files in the repo, see tests/test_cpr.py):

    "free-text header: tank, trial, female, male side, date, clock times"
    TIME=          10            <- clock ticks per second
    17.00      8                 <- key code, then N = number of numbers that follow
     2555 -2602  5376 -5385 ...  <- N numbers: on-time, then NEGATIVE off-time, pairs
     ... 0 0 0                   <- zero padding up to the line width (ignored)
    18.00     34
    ...

Numbers may wrap across lines anywhere, so the file is read as one token stream.
Behaviors are kept as opaque labels ("k17"); no key-to-behavior mapping is used here.

Best practice followed: the parser is STRICT (it raises or records a warning on anything that
does not fit the layout) instead of guessing, and every file is identified by a hash of its
parsed content so exact duplicates can be removed reliably.
"""
from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

_ALT = re.compile(r"^(\d+)([+-])(\d+)$")
PHASE_FOLDERS = ("COURTSH", "COURT", "PARENT", "PCOURT", "PRECOURT")


@dataclass(frozen=True)
# One key press: which key, and when it went down / up (in clock ticks).
class Interval:
    key: str          # opaque behavior label, e.g. "k17"
    start: int        # clock ticks
    end: int          # clock ticks


@dataclass
# One parsed BEAST .CPR file = one observer coding one animal for one recording.
# `meta` holds tank / female / male side / trial parsed from the free-text header;
# `content_hash` identifies duplicate copies of the same recording.
class Session:
    path: str
    header: str
    ticks_per_second: int
    intervals: List[Interval]
    phase: str                        # COURT / PARENT / PCOURT / PRECOURT (folder-derived)
    meta: Dict[str, Optional[str]]
    content_hash: str
    warnings: List[str] = field(default_factory=list)

    @property
    def name(self) -> str:
        return os.path.basename(self.path)

    def onsets(self) -> List[Tuple[int, str]]:
        """(start_tick, key) sorted by time; ties broken by key for determinism."""
        return sorted((iv.start, iv.key) for iv in self.intervals)


# Recording phase (COURT / PARENT / PCOURT / PRECOURT) is read from the folder name, because the
# files themselves do not say.  Loose files outside the folders are courtship sessions.
def _phase_from_path(path: str) -> str:
    parts = os.path.normpath(path).split(os.sep)
    for p in reversed(parts[:-1]):
        if p.upper() in PHASE_FOLDERS:
            return "COURT" if p.upper() == "COURTSH" else p.upper()
    return "COURT"  # loose F/R-prefixed files next to the folders are courtship sessions


# Pull tank, trial, female number, male side, day and date out of the header text with regexes.
# Missing fields become None (never guessed).
def parse_header(header: str) -> Dict[str, Optional[str]]:
    h = header.lower()
    # first capture group of `pattern` in the lower-cased header, or None
    def grab(pattern):
        m = re.search(pattern, h)
        return m.group(1) if m else None
    return {
        "tank": grab(r"tank\s*(\d+)"),
        "trial": grab(r"(\d+)(?:st|nd|rd|th)\s+trial"),
        "female": grab(r"female\s*(\d+)"),
        "male_side": grab(r"\b(left|right)\s+male"),
        "day": grab(r"\bday\s*(\d+)"),
        "date": grab(r"(\d{1,2}-\d{1,2}-\d{2})"),
    }


# Parse the text of a .CPR file: header line, 'TIME= <ticks/s>', then key events.  Two layouts are
# understood: 'key start end' triples, and 'time+key' / 'time-key' press/release pairs.
# Anything odd is recorded in Session.warnings instead of being silently skipped.
def parse_cpr_text(text: str, path: str = "<memory>") -> Session:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    first, _, rest = text.partition("\n")
    m = re.match(r'\s*"(.*)"\s*$', first)
    header = m.group(1) if m else first.strip()
    warnings: List[str] = []

    toks = rest.split()
    if len(toks) < 2 or toks[0] != "TIME=":
        raise ValueError(f"{path}: missing TIME= line")
    tps = int(toks[1])
    i = 2
    intervals: List[Interval] = []
    open_on: Dict[str, int] = {}          # for the alternate "time+key"/"time-key" layout
    while i < len(toks):
        tok = toks[i]
        alt = _ALT.match(tok)
        if alt:
            # Alternate export layout used by one file in the repo: "350+50" = key 50 pressed at
            # tick 350, "359-50" = key 50 released at tick 359.
            t, sign, code = int(alt.group(1)), alt.group(2), alt.group(3)
            key = f"k{int(code)}"
            if sign == "+":
                if key in open_on:
                    warnings.append(f"{key}: press at {t} while already down since {open_on[key]}")
                open_on[key] = t
            elif key in open_on:
                intervals.append(Interval(key, open_on.pop(key), t))
            else:
                warnings.append(f"{key}: release at {t} with no press")
            i += 1
            continue
        if "." not in tok:
            # stray padding between events; only zeros are acceptable
            if tok != "0":
                warnings.append(f"unexpected token {tok!r} outside an event block")
            i += 1
            continue
        code = int(float(tok))
        key = f"k{code}"
        n = int(toks[i + 1])
        nums = [int(x) for x in toks[i + 2: i + 2 + n]]
        if len(nums) != n:
            warnings.append(f"{key}: declared {n} numbers, file ends after {len(nums)}")
        i += 2 + n
        if n % 2:
            warnings.append(f"{key}: odd count {n}")
        for a, b in zip(nums[0::2], nums[1::2]):
            if a < 0 or b > 0 or a == 0 and b == 0:
                if a == 0 and b == 0:
                    continue  # zero pair inside the declared block: treat as padding
                warnings.append(f"{key}: bad sign pattern on/off = {a},{b}")
            on, off = abs(a), abs(b)
            if off < on:
                warnings.append(f"{key}: off before on ({on}->{off}); swapped")
                on, off = off, on
            intervals.append(Interval(key, on, off))
    for key, t in open_on.items():
        warnings.append(f"{key}: press at {t} never released")
    # Hash the parsed content (not the raw text) so the same session saved in two layouts
    # is recognised as one session.
    canon = repr((tps, sorted((iv.key, iv.start, iv.end) for iv in intervals)))
    return Session(
        path=path, header=header, ticks_per_second=tps, intervals=intervals,
        phase=_phase_from_path(path), meta=parse_header(header),
        content_hash=hashlib.sha1(canon.encode()).hexdigest(),
        warnings=warnings,
    )


# Read one file from disk (latin-1 because the legacy files are not UTF-8) and parse it.
def load_cpr(path: str) -> Session:
    with open(path, "rb") as f:
        return parse_cpr_text(f.read().decode("latin-1"), path)


# All .CPR files under `root`, in sorted order so every run sees the data in the same order.
def find_cpr_files(root: str) -> List[str]:
    out = []
    for d, _, files in os.walk(root):
        for f in files:
            if f.upper().endswith(".CPR"):
                out.append(os.path.join(d, f))
    return sorted(out)


def load_unique_sessions(root: str) -> Tuple[List[Session], Dict[str, List[str]]]:
    """Load every .CPR under root, drop byte-for-byte (whitespace-normalised) duplicates.

    Returns (sessions, duplicates) where duplicates maps kept-path -> [dropped paths].
    The repo stores the same session in several folders; counting them all would
    triple-count behaviour and leak test data into training data.
    """
    seen: Dict[str, Session] = {}
    dups: Dict[str, List[str]] = {}
    for p in find_cpr_files(root):
        s = load_cpr(p)
        if s.content_hash in seen:
            dups.setdefault(seen[s.content_hash].path, []).append(p)
        else:
            seen[s.content_hash] = s
    return list(seen.values()), dups
