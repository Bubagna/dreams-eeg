"""The two English figures of docs/01-cinebrain-data-check.md. Usage: figures_en.py RESULTS_DIR FIGURE_DIR"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

d, dst = Path(sys.argv[1]), Path(sys.argv[2])
A, C, K, TH = (json.load(open(d / f)) for f in ("align_new.json", "confirm.json", "picture_clock.json", "theme.json"))
BLUE, ORANGE, INK, GREY, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "Arial", "font.size": 12, "text.color": INK, "axes.labelcolor": GREY, "xtick.color": INK, "ytick.color": INK,
                     "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False, "savefig.dpi": 150})
STEP = 95 * 1001 / 24000  # seconds of film between the starts of two picture clips


def clean(ax, title, axis, pad=14):
    ax.grid(axis=axis, color=GRID, lw=.8), ax.set_axisbelow(True), ax.tick_params(length=0)
    ax.set_title(title, loc="left", fontsize=13, pad=pad, fontweight="bold")


# clock of the picture clips, no EEG
fig, (ax, bx) = plt.subplots(1, 2, figsize=(13, 5.4))
n, v = [q["N"] for q in K["clock"]], [q["z0"] for q in K["clock"]]
ax.plot(n, v, color=BLUE, lw=2, zorder=3), ax.plot(95, max(v), "o", ms=10, color=BLUE, mec="white", mew=1.5, zorder=4)
ax.axvline(96, color=GREY, lw=1, ls=(0, (4, 3)), zorder=1)
ax.text(94.8, max(v), "95 frames = 3.96 s", va="center", ha="right", fontweight="bold", bbox=dict(fc="white", ec="none", pad=2), zorder=5)
ax.text(96.15, 11, "96 frames = 4.00 s,\nthe step that we assumed", va="center", fontsize=11, color=GREY)
ax.set_xlim(92, 100), ax.set_ylim(-3, 22)
ax.set_xlabel("Film frames from one clip to the next"), ax.set_ylabel("Agreement of motion and sound (z)")
clean(ax, "How far each video clip moves in the film", "y")
i = np.arange(271)
bx.plot(i * 4 / 60, i * (4 - STEP), color=BLUE, lw=2.5, zorder=3)
t = np.array([[TH["S09E04"][f"S09E{k:02d}"][4], TH["S09E04"][f"S09E{k:02d}"][5]] for k in range(1, 11)])
off = np.mean(t[:, 1] - t[:, 0] * 4 / STEP)
bx.plot(t[:, 0] / 60, t[:, 1] - t[:, 0] - off, "o", ms=8, color=ORANGE, mec="white", mew=1.2, zorder=4)
bx.axhline(4, color=GREY, lw=1, ls=(0, (4, 3)), zorder=1), bx.text(.1, 4.15, "one whole clip", fontsize=11, color=GREY, va="bottom")
bx.text(15.2, 9.6, "about 10 s at the end", ha="right", va="center", fontweight="bold")
bx.annotate("measured on the opening song,\n10 episodes", (t[:, 0].max() / 60, 2.05), (5.6, 1.0), fontsize=11, va="center", arrowprops=dict(arrowstyle="-", color=GREY, lw=1))
bx.set_xlim(0, 18.2), bx.set_ylim(0, 11), bx.set_xticks(range(0, 19, 3))
bx.set_xlabel("Minute of the episode"), bx.set_ylabel("Delay of the pictures (seconds)")
clean(bx, "Error when one clip is paired with every 4 s of EEG", "y")
fig.tight_layout(w_pad=3)
fig.savefig(dst / "cinebrain_picture_clock.png", facecolor="white")

# EEG against sound in the corrected files, and the delays of Season 7
fig, (ax, bx) = plt.subplots(1, 2, figsize=(13, 7.6))
r = {q["name"]: q["episodes"] for q in A["reports"]}
eps = r["Season 9, decoder A"] + r["S09E09-10, fixed check, decoder A"] + r["Season 7, decoder A"]
y = np.r_[np.arange(10), np.arange(10) + 11]
for yy, q in zip(y, eps):
    ax.plot([q["best_other_z"], q["z"]], [yy, yy], color=GRID, lw=2, zorder=1)
    ax.plot(q["best_other_z"], yy, "o", ms=8, color="#b0b0b0", mec="white", mew=1.2, zorder=3)
    ax.plot(q["z"], yy, "o", ms=10, color=BLUE, mec="white", mew=1.5, zorder=4)
ax.set_yticks(y, [q["episode"] for q in eps], fontsize=10.5), ax.set_ylim(21, -1), ax.set_xlim(0, 6)
ax.set_xlabel("Strength of the match at the logged time (z)")
ax.plot([], [], "o", ms=10, color=BLUE, label="sound of the right episode"), ax.plot([], [], "o", ms=8, color="#b0b0b0", label="best of the wrong episodes")
clean(ax, "Corrected files, subject 1, logged time", "x", 30)
S = {s: {q["episode"]: q["15s"] for q in C[f"subject {s}"]["episodes"]} for s in (1, 2)}
names = [f"S09E{k:02d}" for k in range(1, 9)] + [f"S07E{k:02d}" for k in range(1, 11)]
y, hidden = np.r_[np.arange(8), np.arange(10) + 9], 0
bx.axvline(0, color=GREY, lw=1, ls=(0, (4, 3)), zorder=1)
for yy, name in zip(y, names):
    for s, col, dy in ((1, BLUE, -.17), (2, ORANGE, .17)):
        if name not in S[s]:
            bx.text(3.2, yy + dy, "subject 2 left out: wrong time in the log", fontsize=9, color=GREY, va="center", ha="right")
            continue
        z, lag, p = S[s][name]
        if -1.2 < lag < 3.2:
            bx.plot(lag, yy + dy, "o", ms=9, mfc=col if p < .05 else "white", mec=col, mew=1.8, zorder=4)
        else:
            hidden += 1
bx.set_yticks(y, names, fontsize=10.5), bx.set_ylim(20, -1), bx.set_xlim(-1.2, 3.2), bx.set_xticks(range(-1, 4))
bx.set_xlabel("Delay of the EEG with the best match (seconds)")
for lab, kw in (("subject 1", dict(color=BLUE)), ("subject 2", dict(color=ORANGE)), ("weak peak", dict(mfc="white", mec=GREY, mew=1.8, color=GREY))):
    bx.plot([], [], "o", ms=9, ls="", label=lab, **kw)
bx.text(3.2, 19.8, f"Not drawn: {hidden} weak peaks outside this range", fontsize=9.5, color=GREY, ha="right", va="bottom")
clean(bx, "Raw EEG: delay of each episode against the sound", "x", 30)
for a, k in ((ax, 2), (bx, 3)):
    a.legend(loc="lower left", bbox_to_anchor=(-.02, .99), ncol=k, frameon=False, fontsize=11, handletextpad=.2, columnspacing=1.2)
fig.tight_layout(w_pad=3)
fig.savefig(dst / "cinebrain_new_files.png", facecolor="white")
