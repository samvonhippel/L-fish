"""
ethograms.py - one ethogram page per recording, labelled from ethogram.csv.

An ethogram is the raw record of one session: for each key that was pressed, a row of bars, one bar per press,
from the moment it went down to the moment it was released (time in minutes).  Rows are labelled "[key] behaviour"
from the ethogram table (ethogram.py), so a label change is a one-line edit of ethogram.csv.  Nothing is cleaned:
repeated presses of one key are all drawn.  Keys that the table does not know are labelled "[#event] unknown".

    python -m lfish.ethograms [--root PATH] [--out FILE.pdf]
or  ./run.sh --ethograms      (writes ethograms.pdf next to the machine files)
"""
from __future__ import annotations

import argparse
import os
from collections import Counter

from .ethogram import ROWS, KEY_LETTERS, BEHAVIOUR_NAMES, CONTROL_KEYS
from .traces import role_of

BLUE, ORANGE, GREY = "#1f6fb2", "#d1603d", "#777777"


def _label(event: int) -> str:
    L = KEY_LETTERS.get(event)
    if L is None:
        return f"[#{event}] unknown"
    return f"[{L}] {BEHAVIOUR_NAMES[L]}"


def write_ethograms(sessions, path: str) -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    n = len(sessions)
    with PdfPages(path) as pdf:
        for idx, s in enumerate(sessions, 1):
            role = role_of(s)
            colour = BLUE if role == "F" else ORANGE
            by = {}
            for iv in s.intervals:
                by.setdefault(int(iv.key[1:]), []).append((iv.start / s.ticks_per_second / 60.0, iv.end / s.ticks_per_second / 60.0))
            rows = sorted(by)
            fig, ax = plt.subplots(figsize=(11, 2.2 + 0.45 * max(1, len(rows))))
            for r, ev in enumerate(rows):
                spans = by[ev]
                ax.broken_barh([(a, max(b - a, 0.02)) for a, b in spans], (r - 0.35, 0.7), color=colour if ev in KEY_LETTERS else GREY)
            ax.set_yticks(range(len(rows)))
            ax.set_yticklabels([f"{_label(e)}  (n={len(by[e])})" for e in rows], fontsize=9)
            ax.set_ylim(len(rows) - 0.4, -0.7)
            ax.set_xlabel("Time (minutes)")
            ax.set_xlim(0, max([b for v in by.values() for _, b in v] + [1]) * 1.02)
            ax.grid(axis="x", alpha=0.25)
            fig.suptitle(f"[{s.phase}] {s.header}   {s.name}", fontsize=11, x=0.01, ha="left")
            ax.set_title(f"{len(s.intervals)} total bouts · {len(rows)} event types · session {idx}/{n} · {'female' if role == 'F' else 'male'}"
                         f" (blue = female, orange = male)", fontsize=9, loc="left")
            fig.tight_layout(rect=(0, 0, 1, 0.95))
            pdf.savefig(fig)
            plt.close(fig)
    return n


def main(argv=None):
    from .cpr import load_unique_sessions
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.path.join(here, "..", ".."))
    ap.add_argument("--out", default=os.path.join(here, "..", "results_final", "ethograms.pdf"))
    a = ap.parse_args(argv)
    sessions, _ = load_unique_sessions(a.root)
    print(f"{write_ethograms(sessions, a.out)} pages -> {a.out}")


if __name__ == "__main__":
    main()
