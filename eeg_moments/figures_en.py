"""English versions of two figures of figures.py, without the CineBrain rows: those tests used wrong pairs of EEG and picture (docs/01-cinebrain-data-check.md).

Usage: figures_en.py RESULTS_DIR FIGURE_DIR
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
R = {s: json.load(open(src / f"sub-{s:02}/results.json")) for s in (1, 2)}
BLUE, ORANGE, INK, GREY, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "Arial", "font.size": 12, "text.color": INK, "axes.labelcolor": GREY, "xtick.color": GREY, "ytick.color": INK,
                     "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False, "savefig.dpi": 150})


def draw(rows, title, xlabel, name, height):
    fig, ax = plt.subplots(figsize=(11, height))
    y, ticks = 0, []
    for label, key in rows:
        if key is None:
            ax.text(0.4, y + 0.2, label, fontweight="bold", va="center", bbox=dict(fc="white", ec="none", pad=2), zorder=5)
            y += 1.1
            continue
        for s, c, dy in ((1, BLUE, -0.19), (2, ORANGE, 0.19)):
            v, (lo, hi) = R[s][key]["pct"], R[s][key]["ci"]
            ax.plot([lo, hi], [y + dy] * 2, color=c, lw=2, solid_capstyle="round")
            ax.plot(v, y + dy, "o", ms=8, color=c, mec="white", mew=1.5, zorder=3)
            ax.text(hi + 0.008, y + dy, f"{v:.2f}", va="center", fontsize=9.5)
        ticks.append((y, label))
        y += 1
    ax.set_yticks(*zip(*ticks)), ax.tick_params(length=0), ax.set_ylim(y - 0.3, -0.7), ax.set_xlim(0.4, 1.0)
    ax.axvline(0.5, color=GREY, lw=1, ls=(0, (4, 3)), zorder=1)
    ax.grid(axis="x", color=GRID, lw=0.8), ax.set_axisbelow(True)
    ax.set_xlabel(xlabel), ax.set_title(title, loc="left", fontsize=13.5, pad=14, fontweight="bold", x=0)
    ax.legend(handles=[plt.Line2D([], [], marker="o", lw=2, ms=8, color=c, mec="white", label=f"subject {s}") for s, c in ((1, BLUE), (2, ORANGE))],
              loc="upper right", frameon=False, fontsize=11)
    fig.tight_layout()
    fig.savefig(dst / name, facecolor="white")


X = "Mean rank of the right video (0.5 = chance, 1 = always first)"
draw([("Same video in two halves\nof the recording", "identity | EEG 0-3.5 s, odd/even"), ("Linear model", "ridge | semantic"), ("First encoder", "encoder | frozen"),
      ("Repaired encoder\n(keeps the order in time)", "encoder | repaired")], "EEG Moments: finding the right video among 102 new ones", X, "eeg_moments_result.png", 4.8)
one = " | 1 repetitions"
draw([("All the data (about 6000 trials)", None), ("Linear model, 24 viewings in the test", "ridge | semantic"), ("Linear model, one viewing in the test", "ridge | semantic" + one),
      ("Only 2000 single trials, one viewing in the test", None), ("Linear model", "bridge | ridge, 1000 videos x 2" + one), ("Linear model without the first second", "bridge | ridge, 1.0-3.5 s" + one),
      ("Linear model, settings used on CineBrain", "bridge | ridge as on CineBrain" + one), ("First encoder", "bridge | encoder, 1000 videos x 2" + one)],
     "EEG Moments: what is left with fewer data", X, "eeg_moments_fewer_data.png", 6.4)
