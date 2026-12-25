"""
ethogram.py - the ONE place where key numbers become behaviour names.

The table is `ethogram.csv` (next to run.sh): for each role (F female, M male, control) the CPR event number,
the key letter on the keyboard, the behaviour name, and a note.  It comes from Dr. von Hippel's e-mail of
25 Dec 2026 (he re-watched the video and checked his dissertation).  Edit the CSV, not the code, to change a
name or add a key: the machines, the pictures, the reports and the ethogram plots all read it.

  * the event number is the keyboard scan code minus one (event 17 = the E key);
  * `control` rows (space bar = error, Shift L / Shift R = which male) are never behaviours: the loader
    in traces.py drops them and counts them;
  * a behaviour is any F or M row.
"""
from __future__ import annotations

import csv
import os

PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ethogram.csv")


def load(path: str = PATH) -> list:
    with open(path, newline="") as f:
        rows = [{k: (v or "").strip() for k, v in r.items()} for r in csv.DictReader(f)]
    for r in rows:
        r["event"] = int(r["event"])
    return rows


ROWS = load()
# {event number: key letter} for behaviours (one letter per event, the same for female and male)
KEY_LETTERS = {}
for _r in ROWS:
    if _r["role"] in ("F", "M"):
        assert KEY_LETTERS.setdefault(_r["event"], _r["key"]) == _r["key"], "one event, two different keys"
# {key letter: behaviour name}
BEHAVIOUR_NAMES = {}
for _r in ROWS:
    if _r["role"] in ("F", "M"):
        assert BEHAVIOUR_NAMES.setdefault(_r["key"], _r["behaviour"]) == _r["behaviour"], "one key, two different names"
# {"k56": "space bar = coding error", ...}
CONTROL_KEYS = {f"k{r['event']}": f"{r['key']} = {r['behaviour']}" + (f" ({r['note']})" if r["note"] else "")
                for r in ROWS if r["role"] == "control"}
