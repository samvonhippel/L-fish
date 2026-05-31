#!/usr/bin/env python3
"""
Visualize BEAST CPR behavioral time-series data.

Produces visualize_cpr.pdf with five panels:
  1. Keyboard layout — confirmed vs unknown keys
  2. Ethogram gallery — raw time-series for one session per type
  3. Bout-count heatmap — which events appear in which session types
  4. Bout-duration distributions — violin plots per event
  5. Temporal patterns — when within a session do bouts occur
"""

import os, re, glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.backends.backend_pdf import PdfPages
from collections import defaultdict

# ── Keyboard mapping ───────────────────────────────────────────────────────────
# Event number in CPR files = DOS AT keyboard scan code of the key pressed
KEY_NAMES = {
    17: "W",  18: "E",  21: "Y",  22: "U",  23: "I",
    30: "A",  31: "S",  32: "D",  35: "H",  36: "J",
    43: "\\", 44: "Z",  45: "X",  46: "C",  50: "M",
}

# Confirmed from readable stickers (event_number → behavior label)
CONFIRMED = {
    22: "HEAD UP\nRIGHT",   # U
    23: "FLEE",             # I
    31: "BORE",             # S (sticker: 4 letters, starts B, ends E)
    32: "GLUE",             # D (sticker looks like "glue")
    36: "ZIG ZAG",          # J
    45: "PLACE\nMAT",       # X
    50: "CHASE",            # M
}

ALL_EVENTS = sorted(KEY_NAMES.keys())

# Consistent color per event (used across all figures)
_cmap = plt.cm.tab20(np.linspace(0, 1, len(ALL_EVENTS)))
COLORS = {e: _cmap[i] for i, e in enumerate(ALL_EVENTS)}

def short_label(e, key_only=False):
    k = KEY_NAMES.get(e, f"#{e}")
    if key_only:
        return k
    b = CONFIRMED.get(e, "???")
    return f"[{k}] {b}"


# ── Parser ─────────────────────────────────────────────────────────────────────
def parse_cpr(fp):
    """Return dict with header str and events dict {event_int: [(start_s, end_s), ...]}."""
    with open(fp, "r", encoding="utf-8", errors="ignore") as f:
        raw = f.read().replace("\r\n", "\n").replace("\r", "\n")

    hm = re.match(r'"([^"]+)"', raw)
    header = hm.group(1) if hm else os.path.basename(fp)

    tsm = re.search(r"TIME=\s*(\d+)", raw)
    ts = int(tsm.group(1)) if tsm else 10

    parts = re.split(r"TIME=\s*\d+\n?", raw, maxsplit=1)
    if len(parts) < 2:
        return None
    body = parts[1]

    hdr_re = re.compile(r"^(\d+\.\d+)\s+(\d+)\s*$", re.MULTILINE)
    hdrs = list(hdr_re.finditer(body))

    events = {}
    for i, m in enumerate(hdrs):
        evnum = int(float(m.group(1)))
        end = hdrs[i + 1].start() if i + 1 < len(hdrs) else len(body)
        chunk = body[m.end() : end]
        nums = [int(x) for x in re.findall(r"-?\d+", chunk)]

        bouts, j = [], 0
        while j < len(nums) - 1:
            a, b = nums[j], nums[j + 1]
            if a > 0 and b < 0:
                bouts.append((a / ts, abs(b) / ts))
                j += 2
            else:
                j += 1
        if bouts:
            events[evnum] = bouts

    return {"header": header, "events": events, "path": fp}


# ── Load all sessions ──────────────────────────────────────────────────────────
BASE = os.path.join(
    os.path.dirname(__file__),
    "floppy-disks", "folder1", "other-stuff",
)

all_sessions: dict[str, list] = {"COURT": [], "PARENT": [], "PCOURT": []}
for stype in all_sessions:
    for fp in sorted(glob.glob(os.path.join(BASE, stype, "*.CPR"))):
        d = parse_cpr(fp)
        if d:
            d["type"] = stype
            all_sessions[stype].append(d)

print(
    f"Loaded  {len(all_sessions['COURT'])} COURT  "
    f"{len(all_sessions['PARENT'])} PARENT  "
    f"{len(all_sessions['PCOURT'])} PCOURT"
)

# ── Aggregate statistics ───────────────────────────────────────────────────────
# stats[stype][evnum] -> lists of per-session values
stats: dict = {}
for stype, sessions in all_sessions.items():
    stats[stype] = defaultdict(lambda: {"n_bouts": [], "total_s": [], "bout_s": []})
    for sess in sessions:
        for ev, bouts in sess["events"].items():
            durs = [e - s for s, e in bouts]
            stats[stype][ev]["n_bouts"].append(len(bouts))
            stats[stype][ev]["total_s"].append(sum(durs))
            stats[stype][ev]["bout_s"].extend(durs)


# ═══════════════════════════════════════════════════════════════════════════════
#  Build PDF
# ═══════════════════════════════════════════════════════════════════════════════
OUT = os.path.join(os.path.dirname(__file__), "visualize_cpr.pdf")
with PdfPages(OUT) as pdf:

    # ── PAGE 1: Keyboard layout ────────────────────────────────────────────────
    # Show QWERTY layout; colour-code confirmed vs unknown vs unused keys.
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.set_xlim(0, 14)
    ax.set_ylim(-0.5, 4.5)
    ax.axis("off")
    ax.set_title(
        "Keyboard layout: scan-code → CPR event number\n"
        "Green = confirmed behavior, Orange = in data but unknown, Grey = not seen in data",
        fontsize=11, pad=10,
    )

    # Standard QWERTY rows (key, scan_code, x, y)
    rows = [
        # row y=3  (Q..P)
        [("Q",16,0.5,3),("W",17,1.5,3),("E",18,2.5,3),("R",19,3.5,3),
         ("T",20,4.5,3),("Y",21,5.5,3),("U",22,6.5,3),("I",23,7.5,3),
         ("O",24,8.5,3),("P",25,9.5,3)],
        # row y=2  (A..L)
        [("A",30,0.75,2),("S",31,1.75,2),("D",32,2.75,2),("F",33,3.75,2),
         ("G",34,4.75,2),("H",35,5.75,2),("J",36,6.75,2),("K",37,7.75,2),
         ("L",38,8.75,2),(";",39,9.75,2)],
        # row y=1  (Z../)
        [("Z",44,1.25,1),("X",45,2.25,1),("C",46,3.25,1),("V",47,4.25,1),
         ("B",48,5.25,1),("N",49,6.25,1),("M",50,7.25,1),(",",51,8.25,1),
         (".",52,9.25,1),("/",53,10.25,1),("R⇧",54,11.25,1)],
        # backslash row y=3
        [("\\",43,10.5,3)],
        # spacebar y=0
        [("SPACE",57,5.0,0)],
    ]

    for row in rows:
        for (key, sc, x, y) in row:
            in_data = sc in KEY_NAMES
            confirmed = sc in CONFIRMED
            # also check stickers the user described but aren't in CONFIRMED yet
            user_stickers = {33: "FAN", 48: "BITE", 54: "RIGHT", 57: "ERROR"}
            user_labeled = sc in user_stickers

            if confirmed:
                fc = "#a8e6a3"   # light green
            elif in_data:
                fc = "#ffd9a0"   # light orange — in data, unknown behavior
            elif user_labeled:
                fc = "#c8d8ff"   # light blue — user says sticker exists, not in data
            else:
                fc = "#e0e0e0"   # grey — no sticker, not in data

            rect = mpatches.FancyBboxPatch(
                (x - 0.42, y - 0.38), 0.84, 0.76,
                boxstyle="round,pad=0.05", linewidth=1,
                edgecolor="black", facecolor=fc,
            )
            ax.add_patch(rect)

            # Key letter
            ax.text(x, y + 0.12, key, ha="center", va="center",
                    fontsize=8, fontweight="bold")

            # Behavior label or sticker info
            if confirmed:
                beh = CONFIRMED[sc].replace("\n", " ")
                ax.text(x, y - 0.18, beh, ha="center", va="center",
                        fontsize=5.5, color="#1a5c1a")
            elif in_data:
                ax.text(x, y - 0.18, "???", ha="center", va="center",
                        fontsize=6, color="#7a4000")
            elif user_labeled:
                ax.text(x, y - 0.18, f"({user_stickers[sc]}?)", ha="center",
                        va="center", fontsize=5.5, color="#222299",
                        style="italic")

            # Scan code in tiny font
            ax.text(x + 0.35, y + 0.3, str(sc), ha="right", va="top",
                    fontsize=4, color="#666666")

    legend_patches = [
        mpatches.Patch(color="#a8e6a3", label="Confirmed behavior (sticker readable)"),
        mpatches.Patch(color="#ffd9a0", label="In data — behavior unknown (sticker lost)"),
        mpatches.Patch(color="#c8d8ff", label="User says sticker exists — not seen in data files"),
        mpatches.Patch(color="#e0e0e0", label="Not in data / no sticker noted"),
    ]
    ax.legend(handles=legend_patches, loc="lower left", fontsize=8,
              framealpha=0.9)

    fig.tight_layout()
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)

    # ── PAGE 2: Ethogram gallery ───────────────────────────────────────────────
    # One representative session per type shown as horizontal swimlanes.
    STYPE_COLORS = {"COURT": "#4878d0", "PARENT": "#ee854a", "PCOURT": "#6acc65"}

    def pick_session(sessions):
        """Pick the session with the most distinct event types."""
        return max(sessions, key=lambda s: len(s["events"]))

    fig, axes = plt.subplots(3, 1, figsize=(14, 13))
    fig.suptitle(
        "Ethogram gallery — one representative session per type\n"
        "(each row = one behavior; rectangles = key held down)",
        fontsize=12,
    )

    for ax, stype in zip(axes, ["COURT", "PARENT", "PCOURT"]):
        sess = pick_session(all_sessions[stype])
        evs = sorted(sess["events"].keys())

        # Collect all times to set x-limit
        all_times = [t for ev in evs for (s, e) in sess["events"][ev] for t in (s, e)]
        t_max = max(all_times) if all_times else 1800
        t_max_min = t_max / 60

        # Draw bouts
        for lane, evnum in enumerate(evs):
            y = len(evs) - 1 - lane
            color = COLORS.get(evnum, "#888888")
            for (s, e) in sess["events"][evnum]:
                dur = max(e - s, 0.5)  # minimum width for visibility
                ax.barh(y, dur / 60, left=s / 60,
                        height=0.7, color=color, alpha=0.85,
                        edgecolor="none")

        ax.set_yticks(range(len(evs)))
        ax.set_yticklabels(
            [short_label(evs[len(evs) - 1 - i]) for i in range(len(evs))],
            fontsize=7,
        )
        ax.set_xlim(0, t_max_min)
        ax.set_xlabel("Time (minutes)", fontsize=8)
        ax.set_title(
            f"{stype}  —  {sess['header']}  "
            f"({sum(len(v) for v in sess['events'].values())} total bouts, "
            f"{len(evs)} event types)",
            fontsize=9,
            color=STYPE_COLORS[stype],
        )
        ax.grid(axis="x", linestyle="--", linewidth=0.5, alpha=0.4)
        ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)

    # ── PAGE 3: Bout-count and duration heatmaps ───────────────────────────────
    # Rows = event types, Columns = session types.
    # Cell = median bouts-per-session (left) and median total-seconds-per-session (right).
    stypes = ["COURT", "PARENT", "PCOURT"]
    events_present = sorted(
        {ev for st in stypes for ev in stats[st]},
        key=lambda e: -sum(
            np.median(stats[st][e]["n_bouts"]) if stats[st][e]["n_bouts"] else 0
            for st in stypes
        ),
    )

    def make_matrix(field):
        mat = np.full((len(events_present), len(stypes)), np.nan)
        for j, st in enumerate(stypes):
            for i, ev in enumerate(events_present):
                vals = stats[st][ev][field]
                if vals:
                    mat[i, j] = np.median(vals)
        return mat

    mat_count = make_matrix("n_bouts")
    mat_dur = make_matrix("total_s")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 8))
    fig.suptitle(
        "Behavior frequency and duration across session types\n"
        "(median per session; NaN = behavior not observed in that session type)",
        fontsize=11,
    )

    ylabels = [short_label(e) for e in events_present]

    for ax, mat, title, fmt, cmap in [
        (ax1, mat_count, "Median bouts per session", "{:.0f}", "Blues"),
        (ax2, mat_dur,   "Median total seconds per session", "{:.0f}s", "Oranges"),
    ]:
        im = ax.imshow(mat, aspect="auto", cmap=cmap, vmin=0)
        ax.set_xticks(range(len(stypes)))
        ax.set_xticklabels(stypes, fontsize=10)
        ax.set_yticks(range(len(events_present)))
        ax.set_yticklabels(ylabels, fontsize=8)
        ax.set_title(title, fontsize=10, pad=8)
        plt.colorbar(im, ax=ax, shrink=0.6)

        # Annotate cells
        for i in range(len(events_present)):
            for j in range(len(stypes)):
                v = mat[i, j]
                if not np.isnan(v):
                    ax.text(j, i, fmt.format(v), ha="center", va="center",
                            fontsize=7, color="black" if v < mat[~np.isnan(mat)].max() * 0.6 else "white")
                else:
                    ax.text(j, i, "—", ha="center", va="center",
                            fontsize=8, color="#aaaaaa")

        ax.set_xticks(np.arange(-0.5, len(stypes), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(events_present), 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=1.5)
        ax.tick_params(which="minor", bottom=False, left=False)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)

    # ── PAGE 4: Bout-duration distributions ───────────────────────────────────
    # Violin plot (or box if too few points) for each event, split by session type.
    fig, axes = plt.subplots(3, 5, figsize=(16, 11), sharey=False)
    fig.suptitle(
        "Bout-duration distributions per event type\n"
        "(each panel = one event; violin colour = session type)",
        fontsize=11,
    )

    for ax, evnum in zip(axes.flat, ALL_EVENTS):
        data_by_stype = []
        labels_plot = []
        colors_plot = []
        for st in stypes:
            bd = stats[st][evnum]["bout_s"]
            if bd:
                data_by_stype.append(bd)
                labels_plot.append(st)
                colors_plot.append(STYPE_COLORS[st])

        if data_by_stype:
            parts = ax.violinplot(data_by_stype, showmedians=True, showextrema=True)
            for i, pc in enumerate(parts["bodies"]):
                pc.set_facecolor(colors_plot[i])
                pc.set_alpha(0.7)
            parts["cmedians"].set_colors("black")
            parts["cmedians"].set_linewidth(1.5)
            ax.set_xticks(range(1, len(labels_plot) + 1))
            ax.set_xticklabels(labels_plot, fontsize=7)
            # Clip at 99th percentile to avoid extreme outliers squashing the plot
            all_bd = [v for d in data_by_stype for v in d]
            p99 = np.percentile(all_bd, 99)
            ax.set_ylim(0, min(p99 * 1.1, max(all_bd)))
        else:
            ax.text(0.5, 0.5, "no data", ha="center", va="center",
                    transform=ax.transAxes, fontsize=9, color="grey")

        confirmed = evnum in CONFIRMED
        title_color = "#1a5c1a" if confirmed else "#7a4000"
        ax.set_title(short_label(evnum), fontsize=8, color=title_color)
        ax.set_ylabel("seconds", fontsize=6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="y", labelsize=6)

    # Hide any unused subplots
    for ax in axes.flat[len(ALL_EVENTS):]:
        ax.axis("off")

    legend_patches = [
        mpatches.Patch(color=STYPE_COLORS[st], label=st, alpha=0.8)
        for st in stypes
    ]
    fig.legend(handles=legend_patches, loc="lower right", fontsize=9,
               framealpha=0.9, ncol=3)

    fig.tight_layout(rect=[0, 0.03, 1, 0.96])
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)

    # ── PAGE 5: Temporal patterns within session ───────────────────────────────
    # For each event, show a histogram of when bouts START (as fraction of session).
    # Reveals if the behavior is concentrated early/late or spread throughout.
    fig, axes = plt.subplots(3, 5, figsize=(16, 11), sharey=False, sharex=True)
    fig.suptitle(
        "When do bouts occur within the session?\n"
        "(histogram of bout start-times as fraction of session duration; pooled across sessions)",
        fontsize=11,
    )

    SESSION_DURATION = 1800  # seconds (30 minutes, typical)

    for ax, evnum in zip(axes.flat, ALL_EVENTS):
        fracs = []
        for st in stypes:
            for sess in all_sessions[st]:
                bouts = sess["events"].get(evnum, [])
                if not bouts:
                    continue
                # Estimate session duration from latest event end
                all_ends = [e for b in sess["events"].values() for (_, e) in b]
                sess_dur = max(all_ends) if all_ends else SESSION_DURATION
                for (s, e) in bouts:
                    fracs.append(s / sess_dur)

        if fracs:
            ax.hist(fracs, bins=20, range=(0, 1), color=COLORS.get(evnum, "#888888"),
                    alpha=0.75, edgecolor="white", linewidth=0.5)
            ax.axvline(np.median(fracs), color="black", linestyle="--",
                       linewidth=1, label=f"median={np.median(fracs):.2f}")

        confirmed = evnum in CONFIRMED
        title_color = "#1a5c1a" if confirmed else "#7a4000"
        ax.set_title(short_label(evnum), fontsize=8, color=title_color)
        ax.set_xlabel("Session fraction", fontsize=6)
        ax.set_ylabel("# bouts", fontsize=6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=6)

    for ax in axes.flat[len(ALL_EVENTS):]:
        ax.axis("off")

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)

    # ── PAGE 6: Side-by-side ethogram comparison — all sessions stacked ────────
    # Thin horizontal bars for every session (rows), one column per event type.
    # Helps compare across all sessions simultaneously.
    fig, axes = plt.subplots(1, 3, figsize=(18, 12), sharey=False)
    fig.suptitle(
        "All sessions: proportion of session time spent in each behavior\n"
        "(each row = one session; width proportional to fraction of 30-min window)",
        fontsize=11,
    )

    for ax, stype in zip(axes, stypes):
        sessions = all_sessions[stype]
        n = len(sessions)
        events_here = sorted(
            {ev for sess in sessions for ev in sess["events"]},
        )

        # Build stacked bar: one row per session, stacked by event
        # Sort events by ALL_EVENTS order for consistency
        events_here_sorted = [e for e in ALL_EVENTS if e in events_here]

        y_positions = np.arange(n)
        lefts = np.zeros(n)

        for evnum in events_here_sorted:
            fracs = []
            for sess in sessions:
                bouts = sess["events"].get(evnum, [])
                total = sum(e - s for s, e in bouts)
                fracs.append(total / SESSION_DURATION)
            fracs = np.array(fracs)
            ax.barh(y_positions, fracs, left=lefts,
                    height=0.85,
                    color=COLORS[evnum],
                    alpha=0.85,
                    label=short_label(evnum) if stype == "PCOURT" else "_",
                    edgecolor="none")
            lefts += fracs

        ax.set_xlim(0, 1)
        ax.set_xlabel("Fraction of 30-min session", fontsize=8)
        ax.set_title(f"{stype}  (n={n})", fontsize=10, color=STYPE_COLORS[stype])
        ax.set_yticks([])
        ax.spines[["top", "right", "left"]].set_visible(False)

    # Build legend from PCOURT axis (all events appear there or in other panels)
    legend_handles = [
        mpatches.Patch(color=COLORS[e], label=short_label(e), alpha=0.85)
        for e in ALL_EVENTS
        if any(e in sess["events"] for sessions in all_sessions.values() for sess in sessions)
    ]
    fig.legend(handles=legend_handles, loc="lower center",
               ncol=4, fontsize=7, framealpha=0.9,
               bbox_to_anchor=(0.5, -0.02))

    fig.tight_layout(rect=[0, 0.06, 1, 0.96])
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)

print(f"Saved → {OUT}")

# ═══════════════════════════════════════════════════════════════════════════════
#  Per-session ethogram PDF — one page per session
# ═══════════════════════════════════════════════════════════════════════════════
OUT2 = os.path.join(os.path.dirname(__file__), "ethograms_all.pdf")

# Flatten all sessions in order: COURT, PARENT, PCOURT, sorted by filename
ordered_sessions = []
for stype in ["COURT", "PARENT", "PCOURT"]:
    for sess in all_sessions[stype]:
        ordered_sessions.append(sess)

total = len(ordered_sessions)
print(f"Writing {total} ethogram pages → {OUT2}")

with PdfPages(OUT2) as pdf:
    for idx, sess in enumerate(ordered_sessions):
        stype = sess["type"]
        evs = sorted(sess["events"].keys())

        if not evs:
            continue

        all_times = [t for ev in evs for (s, e) in sess["events"][ev] for t in (s, e)]
        t_max_min = max(all_times) / 60 if all_times else 30

        fig, ax = plt.subplots(figsize=(14, max(3, len(evs) * 0.55 + 1.5)))

        for lane, evnum in enumerate(evs):
            y = len(evs) - 1 - lane
            color = COLORS.get(evnum, "#888888")
            confirmed = evnum in CONFIRMED
            for (s, e) in sess["events"][evnum]:
                dur = max(e - s, 0.3)
                ax.barh(y, dur / 60, left=s / 60,
                        height=0.7, color=color, alpha=0.85, edgecolor="none")
            # Shade label background green/orange to flag known vs unknown
            label_color = "#1a5c1a" if confirmed else "#7a4000"
            ax.text(-0.3, y, short_label(evnum), ha="right", va="center",
                    fontsize=8, color=label_color,
                    fontweight="bold" if confirmed else "normal",
                    transform=ax.get_yaxis_transform())

        ax.set_yticks([])
        ax.set_xlim(0, t_max_min)
        ax.set_xlabel("Time (minutes)", fontsize=9)
        ax.set_title(
            f"[{stype}]  {sess['header']}  —  {os.path.basename(sess['path'])}\n"
            f"{sum(len(v) for v in sess['events'].values())} total bouts  ·  "
            f"{len(evs)} event types  ·  session {idx+1}/{total}",
            fontsize=9,
            color=STYPE_COLORS[stype],
            loc="left",
        )
        ax.grid(axis="x", linestyle="--", linewidth=0.5, alpha=0.4)
        ax.spines[["top", "right", "left"]].set_visible(False)

        # Legend at bottom — only events present in this session
        legend_patches = [
            mpatches.Patch(
                color=COLORS.get(e, "#888"),
                label=short_label(e),
                alpha=0.85,
            )
            for e in evs
        ]
        ax.legend(
            handles=legend_patches,
            loc="lower center",
            bbox_to_anchor=(0.5, -0.28),
            ncol=min(len(evs), 7),
            fontsize=7,
            framealpha=0.9,
        )

        fig.tight_layout(rect=[0.08, 0.1, 1, 1])
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

        if (idx + 1) % 50 == 0:
            print(f"  {idx+1}/{total} done")

print(f"Saved → {OUT2}")
