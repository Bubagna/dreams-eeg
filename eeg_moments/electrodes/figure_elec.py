"""Figure 24, same style as ../slow_replication/figure_rep.py. Usage: figure_elec.py RESULTS_DIR OUT_FILE TITLE SUBTITLE"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

d, dst, title, sub = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4].replace("\\n", "\n")
R, POS, LAY, TWO = (json.load(open(d / f)) for f in ("summary.json", "positions.json", "layouts.json", "summary_twopart.json"))
BLUE, ORANGE, INK, GREY, GRID, SOFT = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6", "#c4c4c4"
plt.rcParams.update({"font.family": "Arial", "font.size": 12, "text.color": INK, "axes.labelcolor": GREY, "xtick.color": INK, "ytick.color": GREY,
                     "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False, "savefig.dpi": 170})
it = lambda v, n=2: f"{v:.{n}f}".replace(".", ",")
COUNTS, V = (8, 16, 32, 64), R["values"]["first | Fz"]
x = {8: 0, 16: 1, 32: 2, 64: 3, 127: 4}
fig = plt.figure(figsize=(15, 11.4))
top = fig.add_gridspec(1, 2, left=0.06, right=0.985, top=0.835, bottom=0.41, wspace=0.13)
rng = np.random.default_rng(1)
for q, (c, name) in enumerate((("averaged", "Media di 3-6 visioni dello stesso video"), ("single", "Una sola visione del video"))):
    ax = fig.add_subplot(top[q])
    f = V[c]["full 127"]
    ax.axhspan(0.5 + 0.9 * (f["value"] - 0.5), f["value"], color="#eef4fc", zorder=0, lw=0)
    ax.axhline(f["value"], color=INK, lw=1, ls=(0, (1, 2)), zorder=1)
    ax.axhline(0.5, color=GREY, lw=1, ls=(0, (4, 3)), zorder=1)
    ax.text(4.55, 0.4975, "a caso", ha="right", va="top", fontsize=10.5, color=GREY)
    for n in COUNTS:
        r = np.array(R["random"][f"first | {c} | {n}"]["values"])
        ax.scatter(x[n] + rng.uniform(-0.05, 0.05, len(r)), r, s=22, color=SOFT, lw=0, zorder=2)
    for p, col, dx in (("spread", ORANGE, -0.17), ("posterior", BLUE, 0.17)):
        m = [V[c][f"{p} {n}"] for n in COUNTS]
        xs = [x[n] + dx for n in COUNTS]
        ax.plot(xs, [a["value"] for a in m], color=col, lw=1.5, alpha=0.5, zorder=3)
        for u, a in zip(xs, m):
            ax.plot([u, u], a["ci"], color=col, lw=2.5, solid_capstyle="round", zorder=4)
            ax.plot(u, a["value"], "o", ms=9, color=col, mec="white", mew=1.5, zorder=5)
            below = p == "spread"
            ax.text(u - 0.13 if below else u, a["ci"][0] - 0.002 if below else a["ci"][1] + 0.003, it(a["value"], 3), ha="center", va="top" if below else "bottom", fontsize=10.5, color=INK, zorder=6)
    ax.plot([4, 4], f["ci"], color=INK, lw=3, solid_capstyle="round", zorder=4)
    ax.plot(4, f["value"], "D", ms=9, color=INK, mec="white", mew=1.5, zorder=5)
    ax.text(4, f["ci"][0] - 0.004, it(f["value"], 3), fontsize=10.5, va="top", ha="center")
    t = TWO["first"]["values"][f"full 127 | {c}"]
    ax.plot([4.25, 4.25], t["ci"], color=INK, lw=1.5, zorder=4)
    ax.plot(4.25, t["value"], "D", ms=8, color="white", mec=INK, mew=1.5, zorder=5)
    ax.text(4.25, t["ci"][1] + 0.003, it(t["value"], 3), fontsize=10.5, va="bottom", ha="center")
    ax.set_xticks(list(x.values()), ["8", "16", "32", "64", "127\n(tutti)"])
    ax.set_xlim(-0.6, 4.6), ax.set_ylim(0.488, 0.752)
    ax.yaxis.set_major_formatter(lambda v, _: it(v))
    ax.grid(axis="y", color=GRID, lw=0.8), ax.set_axisbelow(True), ax.tick_params(length=0)
    ax.set_title(name, loc="left", fontsize=13, pad=10)
    ax.set_xlabel("Numero di elettrodi")
    if q == 0:
        ax.set_ylabel("Rango medio del video giusto (0,5 = a caso, 1 = sempre primo)")

P = np.array([POS[n] for n in LAY["names"]])
centre = np.array([0, np.mean([POS["T7"][1], POS["T8"][1]]), np.mean([POS["T7"][2], POS["T8"][2]])])


def flat(p):  # azimuthal projection from the vertex; T7/T8 lie close to the circle
    q = np.asarray(p) - centre
    a = np.arctan2(np.hypot(q[..., 0], q[..., 1]), q[..., 2]) / (np.pi / 2)
    b = np.arctan2(q[..., 1], q[..., 0])
    return np.stack([a * np.cos(b), a * np.sin(b)], -1)


XY = flat(P)
for r, (p, col, lab) in enumerate((("spread", ORANGE, "Su tutta la testa"), ("posterior", BLUE, "Parte posteriore"))):
    for i, n in enumerate(COUNTS):
        ax = fig.add_axes((0.13 + 0.215 * i, 0.185 - 0.155 * r, 0.19, 0.15))
        t = np.linspace(0, 2 * np.pi, 200)
        ax.plot(np.cos(t) * 1.05, np.sin(t) * 1.05, color=GREY, lw=1), ax.plot([-0.12, 0, 0.12], [1.05, 1.2, 1.05], color=GREY, lw=1)
        ax.scatter(*XY.T, s=4, color=SOFT, lw=0)
        ax.scatter(*XY[LAY["sets"][f"{p} {n}"]].T, s=20, color=col, lw=0, zorder=3)
        ax.scatter(*flat(POS["Fz"]), s=20, marker="x", color=INK, lw=1.3, zorder=4)
        ax.set_aspect("equal"), ax.axis("off"), ax.set_xlim(-1.5, 1.5), ax.set_ylim(-1.42, 1.25)
        ax.text(1.12, 0.95, str(n), fontsize=12, fontweight="bold", color=col)
    fig.text(0.02, 0.26 - 0.155 * r, lab, fontsize=12, color=col, fontweight="bold", va="center")
fig.text(0.02, 0.205, "croce = Fz,\nelettrodo di\nriferimento", fontsize=10, color=GREY, va="center", linespacing=1.4)
fig.text(0.02, 0.978, title, fontsize=16, fontweight="bold", va="top")
fig.text(0.02, 0.945, sub, fontsize=11, color=GREY, va="top", linespacing=1.4)
h = [plt.Line2D([], [], marker="o", lw=2, ms=8, color=ORANGE, mec="white", label="Sparsi su tutta la testa"), plt.Line2D([], [], marker="o", lw=2, ms=8, color=BLUE, mec="white", label="Concentrati sulla parte posteriore"),
     plt.Line2D([], [], marker="o", lw=0, ms=5, color=SOFT, label="20 gruppi scelti a caso"), plt.Line2D([], [], marker="D", lw=2, ms=8, color=INK, mec="white", label="Tutti i 127, stesso modello"),
     plt.Line2D([], [], marker="D", lw=1.5, ms=7, color=INK, mfc="white", label="Tutti i 127, modello che può dare più peso alla parte posteriore (aggiunto dopo)"),
     plt.Rectangle((0, 0), 1, 1, color="#dfeafa", label="Perdita sotto il 10 %")]
fig.legend(handles=h, loc="upper left", bbox_to_anchor=(0.012, 0.915), ncol=3, frameon=False, fontsize=11)
fig.savefig(dst)
