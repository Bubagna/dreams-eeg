"""Figure of the test with the right clock. Usage: figure.py RESULTS_DIR it|en OUT_FILE"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t as student

d, lang, dst = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
L = lambda n: json.load(open(d / n))
R, E, C, X, SN, CH = L("ridge_main.json"), L("encoder_main.json"), L("ridge_control.json"), L("cuts_edge.json"), L("encoder_sound.json"), L("follow_change.json")
N = L("corrected.json")
BLUE, ORANGE, INK, GREY, GRID, SOFT = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6", "#b0b0b0"
plt.rcParams.update({"font.family": "Arial", "font.size": 12, "text.color": INK, "axes.labelcolor": GREY, "xtick.color": INK, "ytick.color": INK,
                     "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False, "savefig.dpi": 170})
T = json.load(open(Path(__file__).with_name("figure_text.json")))[lang]
num = lambda v, n=3: f"{v:.{n}f}".replace(".", "," if lang == "it" else ".")

fig = plt.figure(figsize=(15, 11.6))
fig.text(.045, .958, T["title"], fontsize=18.5, fontweight="bold")
fig.text(.045, .925, T["subtitle"], fontsize=13, color=GREY, va="top", linespacing=1.4)

# 1. which clip
ax = fig.add_axes((.215, .09, .325, .755))
rows = [(T["sound"], C["loudness"], INK, 0), (T["linear_old"], R["old clock"], ORANGE, 1.6), (T["linear_new"], R["right clock"], BLUE, 2.6),
        (T["net_old"], E["old clock"], ORANGE, 4.2), (T["net_new"], E["right clock"], BLUE, 5.2), (T["net_nosound"], SN["right clock, sound removed"], BLUE, 6.2),
        (T["rhythm_old"], CH["old clock, sound removed"], ORANGE, 7.8), (T["rhythm_new"], CH["right clock, sound removed"], BLUE, 8.8)]
ax.axvline(.5, color=GREY, lw=1.2, ls=(0, (4, 3)), zorder=1)
for name, r, col, y in rows:
    r = r["episode"]
    # interval and p from the models trained again on moved EEG (null.py), not from the shift test, which is too narrow
    q = N["null encoder episode" if 4 < y < 7 else "null ridge episode"]
    sd = q["sd"] * np.sqrt(1 + 1 / q["runs"])
    h, p = student.ppf(.975, q["runs"] - 1) * sd, student.sf((r["obs"] - q["mean"]) / sd, q["runs"] - 1)
    ax.plot([q["obs"] for q in r["persons"]], [y + .27] * 3, "o", ms=6, mfc="white", mec=SOFT, mew=1.5, zorder=3)
    ax.plot([r["obs"] - h, r["obs"] + h], [y, y], color=col, lw=2.5, solid_capstyle="round", zorder=3)
    ax.plot(r["obs"], y, "o", ms=11, color=col, mec="white", mew=1.5, zorder=4)
    ax.text(.5695, y, num(r["obs"]), va="center", ha="right", fontsize=12, fontweight="bold")
    ax.text(.5695, y + .27, "p < " + num(.001) if p < .001 else "p " + num(p, 2), va="center", ha="right", fontsize=10.5, color=GREY)
ax.set_yticks([q[3] for q in rows], [q[0] for q in rows], fontsize=12), ax.set_ylim(9.4, -.7), ax.set_xlim(.478, .571)
ax.set_xticks([.48, .5, .52, .54, .56], [num(v, 2) for v in (.48, .5, .52, .54, .56)])
ax.text(.4995, -.5, T["chance"], ha="right", va="center", fontsize=11, color=GREY)
ax.grid(axis="x", color=GRID, lw=.8), ax.set_axisbelow(True), ax.tick_params(length=0)
ax.set_xlabel(T["xrank"])
ax.set_title(T["t1"], loc="left", fontsize=13.5, fontweight="bold", pad=12, x=-.523)

# 2. cuts against frames per clip
ax = fig.add_axes((.635, .535, .335, .31))
s = sorted((float(k.split()[-1]), v["z0"]) for k, v in X["new"].items() if k.startswith("scan"))
s = [q for q in s if 93 <= q[0] <= 97]
ax.axvline(95.904, color=GREY, lw=1.2, ls=(0, (4, 3)), zorder=1)
ax.plot(*zip(*s), color=BLUE, lw=2, zorder=3)
top = max(s, key=lambda q: q[1])
ax.plot(*top, "o", ms=11, color=BLUE, mec="white", mew=1.5, zorder=4)
ax.text(94.8, top[1], T["right"], ha="right", va="center", fontsize=12, fontweight="bold")
ax.text(96.0, 8, T["wrong"], ha="left", va="center", fontsize=11.5, color=GREY)
ax.set_xlim(93, 97.3), ax.set_xticks(range(93, 98)), ax.set_ylim(-2.5, 14), ax.grid(axis="y", color=GRID, lw=.8), ax.set_axisbelow(True), ax.tick_params(length=0)
ax.set_xlabel(T["xclock"]), ax.set_ylabel(T["yclock"])
ax.set_title(T["t2"], loc="left", fontsize=13.5, fontweight="bold", pad=12)

# 3. rank against the shift of the pairing
ax = fig.add_axes((.635, .09, .335, .325))
k = np.arange(-15, 16)
ax.axhline(.5, color=GREY, lw=1.2, ls=(0, (4, 3)), zorder=1)
for r, col, lab in ((E["old clock"], ORANGE, T["old"]), (E["right clock"], BLUE, T["new"])):
    v = [r["episode"]["profile"][str(i)] for i in k]
    ax.plot(k * 95 * 1001 / 24000, v, color=col, lw=2.2, label=lab, zorder=3)
ax.set_xlim(-60, 60), ax.set_ylim(.493, .5175), ax.set_yticks([.495, .5, .505, .51, .515]), ax.grid(axis="y", color=GRID, lw=.8), ax.set_axisbelow(True), ax.tick_params(length=0)
ax.yaxis.set_major_formatter(lambda v, _: num(v, 3))
ax.set_xlabel(T["xshift"]), ax.set_ylabel(T["yshift"])
ax.legend(frameon=False, fontsize=11.5, loc="upper left", ncol=2)
ax.set_title(T["t3"], loc="left", fontsize=13.5, fontweight="bold", pad=12)
fig.savefig(dst, facecolor="white")
