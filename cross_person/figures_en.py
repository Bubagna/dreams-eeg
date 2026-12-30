"""The two English figures of docs/10-model-trained-on-other-people.md. Usage: figures_en.py RESULTS_DIR FIGURE_DIR"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

d, dst = Path(sys.argv[1]), Path(sys.argv[2])
R = json.load(open(d / "summary.json"))
L, S, M, C = R["levels averaged"], R["secondary"], R["minutes"], R["contrasts averaged"]
BLUE, ORANGE, INK, GREY, GRID, SOFT = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6", "#c4c4c4"
plt.rcParams.update({"font.family": "Arial", "font.size": 12, "text.color": INK, "axes.labelcolor": GREY, "xtick.color": INK, "ytick.color": GREY,
                     "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False, "savefig.dpi": 150})
K = ["0", "10", "30", "60", "120", "240", "all"]
TICK = ["0", "10 min", "30 min", "1 h", "2 h", "4 h", "7.2 h"]
DASH = (0, (4, 2))


def clean(ax, title, axis):
    ax.set_title(title, loc="left", fontsize=13, pad=12, fontweight="bold")
    ax.tick_params(length=0), ax.set_axisbelow(True), ax.grid(axis=axis, color=GRID, lw=0.8)


fig, (ax, bx) = plt.subplots(1, 2, figsize=(14, 6), width_ratios=[1.25, 1])
clean(ax, "Score against the minutes recorded from the new person", "y")
ax.axhline(0.5, color=GREY, lw=1, ls=(0, (4, 3))), ax.text(6.4, 0.503, "chance", ha="right", va="bottom", fontsize=10.5, color=GREY)
for m, col, ls, mk, fill, lab in (("d", BLUE, "-", "o", BLUE, "linear, own data + 5 other people"), ("b", BLUE, DASH, "s", "white", "network trained on 5 others, then adapted"),
                                  ("c", ORANGE, "-", "o", ORANGE, "linear, own data only"), ("a", ORANGE, DASH, "s", "white", "network, own data only")):
    x = [i for i, k in enumerate(K) if k in L[m]]
    v = [L[m][K[i]] for i in x]
    for i, a in zip(x, v):
        ax.plot([i, i], a["ci"], color=col, lw=1.2, alpha=0.6, zorder=2)
    ax.plot(x, [a["value"] for a in v], color=col, lw=2, ls=ls, marker=mk, ms=8, mfc=fill, mec=col if fill == "white" else "white", mew=1.6, zorder=4, label=lab)
ax.set_xticks(range(7), TICK), ax.set_xlim(-0.35, 6.5), ax.set_ylim(0.47, 0.88)
ax.set_ylabel("Mean rank of the right video"), ax.legend(loc="upper left", ncol=2, frameon=False, fontsize=10, handlelength=2.8, columnspacing=1.4)
clean(bx, "Minutes needed from zero for the same score", "x")
for y, k in zip((3, 2, 1, 0), ("10", "30", "60", "120")):
    r = M[f"d {k} | ac"]
    bx.plot([int(k), r["minutes"]], [y, y], color=SOFT, lw=2, zorder=1)
    bx.plot(r["ci"], [y, y], color=ORANGE, lw=6, alpha=0.3, solid_capstyle="round", zorder=2)
    bx.plot(int(k), y, "o", ms=11, color=BLUE, mec="white", mew=1.6, zorder=4), bx.plot(r["minutes"], y, "o", ms=11, color=ORANGE, mec="white", mew=1.6, zorder=4)
    bx.text(int(k) * (0.9 if k == "120" else 1), y + 0.2, f"{k} min", ha="center", fontsize=11.5)
    bx.text(r["minutes"] * (1.06 if k == "120" else 1), y + 0.2, f"{r['minutes']:.0f} min", ha="center", fontsize=11.5, fontweight="bold")
    bx.text(r["minutes"], y - 0.2, f"{r['ci'][0]:.0f} to {r['ci'][1]:.0f}", ha="center", va="top", fontsize=10, color=GREY)
bx.set_xscale("log"), bx.set_xlim(7, 520), bx.set_ylim(-0.6, 4.2), bx.set_yticks([])
bx.set_xticks([10, 30, 60, 120, 240, 430], ["10", "30", "60", "120", "240", "430"]), bx.set_xticks([], minor=True)
bx.set_xlabel("Minutes recorded from the new person (logarithmic scale)")
bx.legend(handles=[plt.Line2D([], [], color=c, marker="o", ls="", ms=9, label=t) for c, t in ((BLUE, "with the other people"), (ORANGE, "from zero (band: 95 %)"))], loc="upper left", ncol=2, frameon=False, fontsize=10.5)
fig.tight_layout(w_pad=3)
fig.savefig(dst / "cross_person_minutes.png", facecolor="white")

fig, (ax, bx) = plt.subplots(1, 2, figsize=(14, 5.8), width_ratios=[1, 1])
clean(ax, "Gain of the linear model, person by person", "y")
ax.axhline(0, color=GREY, lw=1, ls=(0, (4, 3)))
for i, k in enumerate(K[1:]):
    for r, col, dx in ((C[f"d-c {k}"], BLUE, -0.16), (S[f"noeyes_pool d-c {k}"], GREY, 0.16)):
        ax.scatter(i + dx + np.linspace(-0.08, 0.08, 6), r["people"], s=26, color=col, alpha=0.45, lw=0, zorder=2)
        ax.plot([i + dx - 0.12, i + dx + 0.12], [r["value"]] * 2, color=col, lw=3, solid_capstyle="round", zorder=3)
        if dx < 0:
            ax.text(i + dx, max(r["people"]) + 0.004, f"+{r['value']:.3f}", ha="center", va="bottom", fontsize=10.5)
ax.set_xticks(range(6), TICK[1:]), ax.set_xlim(-0.5, 5.5), ax.set_ylim(-0.012, 0.165), ax.set_ylabel("Difference of mean rank")
ax.legend(handles=[plt.Line2D([], [], color=c, marker="o", lw=3, ms=5, label=t) for c, t in ((BLUE, "complete EEG"), (GREY, "after removing the eye signals"))], loc="upper right", frameon=False, fontsize=10.5)
clean(bx, "Linear model with 10 minutes", "x")
rows = [("own data + other people", L["d"]["10"], BLUE), ("other people; own minutes used only\nfor the scale of the signal", S["stats only 10"], BLUE), ("other people, no own data", L["d"]["0"], BLUE), ("own data only", L["c"]["10"], ORANGE),
        ("own data + other people with\nmixed descriptions", S["wrong d 10"], GREY), ("all the pairs mixed", S["broken d 10"], GREY), ("only before the video starts", S["before d 10"], GREY)]
bx.axvline(0.5, color=GREY, lw=1, ls=(0, (4, 3)))
for y, (t, r, col) in zip(range(6, -1, -1), rows):
    bx.plot(r["ci"], [y, y], color=col, lw=2.5, solid_capstyle="round"), bx.plot(r["value"], y, "o", ms=9, color=col, mec="white", mew=1.5, zorder=4)
    bx.text(r["ci"][1] + 0.006, y, f"{r['value']:.3f}", va="center", fontsize=11)
bx.set_yticks(range(7), [r[0] for r in rows][::-1], fontsize=11, color=INK), bx.set_xlim(0.47, 0.75), bx.set_ylim(-0.6, 6.6)
bx.set_xlabel("Mean rank of the right video (0.5 = chance)")
fig.tight_layout(w_pad=3)
fig.savefig(dst / "cross_person_sources.png", facecolor="white")
