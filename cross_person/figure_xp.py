"""Figure 26. Usage: figure_xp.py RESULTS_DIR OUT_FILE"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

d, dst = Path(sys.argv[1]), Path(sys.argv[2])
R = json.load(open(d / "summary.json"))
L, S, M = R["levels averaged"], R["secondary"], R["minutes"]
BLUE, ORANGE, INK, GREY, GRID, SOFT = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6", "#c4c4c4"
plt.rcParams.update({"font.family": "Arial", "font.size": 12, "text.color": INK, "axes.labelcolor": GREY, "xtick.color": INK, "ytick.color": GREY,
                     "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False, "savefig.dpi": 170})
it = lambda v, n=2: f"{v:.{n}f}".replace(".", ",")
K = ["0", "10", "30", "60", "120", "240", "all"]
TICK = ["0", "10 min", "30 min", "1 h", "2 h", "4 h", "7,2 h"]
fig = plt.figure(figsize=(15, 12.6))
g = fig.add_gridspec(1, 2, left=0.065, right=0.975, top=0.855, bottom=0.545, wspace=0.16, width_ratios=[1.25, 1])
h = fig.add_gridspec(1, 2, left=0.065, right=0.975, top=0.415, bottom=0.115, wspace=0.52, width_ratios=[1.25, 1])


def clean(ax, title, y=True):
    ax.set_title(title, loc="left", fontsize=13.5, pad=12)
    ax.tick_params(length=0), ax.set_axisbelow(True)
    ax.grid(axis="y" if y else "x", color=GRID, lw=0.8)


# A: score against minutes
ax = fig.add_subplot(g[0, 0])
clean(ax, "Riconoscimento del video secondo i minuti registrati sulla persona nuova")
ax.axhline(0.5, color=GREY, lw=1, ls=(0, (4, 3)))
ax.text(6.4, 0.503, "a caso", ha="right", va="bottom", fontsize=10.5, color=GREY)
for m, col, ls, mk, fill in (("a", ORANGE, (0, (4, 2)), "s", "white"), ("c", ORANGE, "-", "o", ORANGE), ("b", BLUE, (0, (4, 2)), "s", "white"), ("d", BLUE, "-", "o", BLUE)):
    x = [i for i, k in enumerate(K) if k in L[m]]
    v = [L[m][K[i]] for i in x]
    ax.plot(x, [a["value"] for a in v], color=col, lw=2, ls=ls, zorder=3)
    for i, a in zip(x, v):
        ax.plot([i, i], a["ci"], color=col, lw=1.2, alpha=0.6, zorder=2)
    ax.plot(x, [a["value"] for a in v], mk, ms=8, color=fill, mec=col if fill == "white" else "white", mew=1.6, zorder=4)
ax.set_xticks(range(7), TICK), ax.set_xlim(-0.35, 6.5), ax.set_ylim(0.47, 0.86)
ax.yaxis.set_major_formatter(lambda v, _: it(v))
ax.set_ylabel("Rango medio del video giusto (0,5 = a caso)")
handles = [plt.Line2D([], [], color=c, ls=l, marker=k, ms=8, lw=2, mfc=f, mec=c if f == "white" else "white", label=t) for c, l, k, f, t in (
    (BLUE, "-", "o", BLUE, "lineare, dati propri + 5 altre persone"), (BLUE, (0, (4, 2)), "s", "white", "rete pre-addestrata su 5 altre, poi adattata"),
    (ORANGE, "-", "o", ORANGE, "lineare, solo dati propri"), (ORANGE, (0, (4, 2)), "s", "white", "rete da zero"))]
ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, 1.015), ncol=2, frameon=False, fontsize=10.5, handlelength=2.8, columnspacing=1.6)

# B: minutes saved
ax = fig.add_subplot(g[0, 1])
clean(ax, "Quanti minuti servirebbero da zero (modello lineare)", y=False)
rows, top = ["10", "30", "60", "120"], 1000
for j, k in enumerate(rows):
    r, y = M[f"d {k} | ac"], len(rows) - 1 - j
    hi = r["ci"][1] if np.isfinite(r["ci"][1]) else top
    ax.plot([int(k), r["minutes"]], [y, y], color=SOFT, lw=2, zorder=1)
    ax.plot([r["ci"][0], hi], [y, y], color=ORANGE, lw=6, alpha=0.3, solid_capstyle="round", zorder=2)
    ax.plot(int(k), y, "o", ms=11, color=BLUE, mec="white", mew=1.6, zorder=4), ax.plot(r["minutes"], y, "o", ms=11, color=ORANGE, mec="white", mew=1.6, zorder=4)
    ax.text(int(k) * (0.93 if k == "120" else 1), y + 0.2, f"{k} min", ha="center", fontsize=11.5)
    ax.text(r["minutes"], y + 0.2, f"{r['minutes']:.0f} min", ha="center", fontsize=11.5, fontweight="bold")
    ax.text(r["minutes"], y - 0.2, f"da {r['ci'][0]:.0f} a {r['ci'][1]:.0f}" if np.isfinite(r["ci"][1]) else f"da {r['ci'][0]:.0f} a oltre 430", ha="center", va="top", fontsize=10, color=GREY)
ax.set_xscale("log"), ax.set_xlim(7, 520), ax.set_ylim(-0.75, 3.75)
ax.set_xticks([10, 30, 60, 120, 240, 430], ["10", "30", "60", "120", "240", "430"]), ax.set_xticks([], minor=True)
ax.set_yticks([])
ax.set_xlabel("Minuti di registrazione della persona nuova (scala logaritmica)")
ax.legend(handles=[plt.Line2D([], [], color=BLUE, marker="o", ls="", ms=9, label="con le altre persone"), plt.Line2D([], [], color=ORANGE, marker="o", ls="", ms=9, label="stesso punteggio da zero (fascia: 95%)")],
          loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False, fontsize=10.5)

# C: gain, single people
ax = fig.add_subplot(h[0, 0])
clean(ax, "Guadagno del modello lineare, persona per persona")
ax.axhline(0, color=GREY, lw=1, ls=(0, (4, 3)))
rng, C = np.random.default_rng(2), R["contrasts averaged"]
for i, k in enumerate(K[1:]):
    for r, col, dx in ((C[f"d-c {k}"], BLUE, -0.16), (S[f"noeyes_pool d-c {k}"], GREY, 0.16)):
        ax.scatter(i + dx + np.linspace(-0.08, 0.08, 6), r["people"], s=26, color=col, alpha=0.45, lw=0, zorder=2)
        ax.plot([i + dx - 0.12, i + dx + 0.12], [r["value"]] * 2, color=col, lw=3, solid_capstyle="round", zorder=3)
        if dx < 0:
            ax.text(i + dx, max(r["people"]) + 0.004, "+" + it(r["value"], 3), ha="center", va="bottom", fontsize=10.5)
ax.set_xticks(range(6), TICK[1:]), ax.set_xlim(-0.5, 5.5), ax.set_ylim(-0.012, 0.165)
ax.yaxis.set_major_formatter(lambda v, _: it(v))
ax.set_ylabel("Differenza di rango medio")
ax.legend(handles=[plt.Line2D([], [], color=c, marker="o", lw=3, ms=5, label=t) for c, t in ((BLUE, "segnale EEG completo"), (GREY, "dopo aver tolto i segnali degli occhi"))], loc="upper right", frameon=False, fontsize=10.5)

# D: what 10 minutes are made of, and controls
ax = fig.add_subplot(h[0, 1])
clean(ax, "Con 10 minuti: da dove viene il risultato (modello lineare)", y=False)
rows = [("propri dati + altre persone", L["d"]["10"], BLUE), ("altre persone, propri minuti usati\nsolo per la scala del segnale", S["stats only 10"], BLUE), ("altre persone, nessun dato proprio", L["d"]["0"], BLUE),
        ("solo dati propri", L["c"]["10"], ORANGE), ("altre persone con descrizioni\nmescolate + propri dati", S["wrong d 10"], GREY), ("tutti gli abbinamenti mescolati", S["broken d 10"], GREY), ("solo prima dell'inizio del video", S["before d 10"], GREY)]
ax.axvline(0.5, color=GREY, lw=1, ls=(0, (4, 3)))
for j, (t, r, col) in enumerate(rows):
    y = len(rows) - 1 - j
    ax.plot(r["ci"], [y, y], color=col, lw=2.5, solid_capstyle="round"), ax.plot(r["value"], y, "o", ms=9, color=col, mec="white", mew=1.5, zorder=4)
    ax.text(max(r["ci"]) + 0.006, y, it(r["value"], 3), va="center", fontsize=11)
ax.set_yticks(range(len(rows)), [r[0] for r in rows][::-1], fontsize=11, color=INK)
ax.set_xlim(0.47, 0.75), ax.set_ylim(-0.6, 6.6)
ax.xaxis.set_major_formatter(lambda v, _: it(v))
ax.set_xlabel("Rango medio del video giusto (0,5 = a caso)")

title, sub, foot = open(d / "figure_text.txt").read().split("\n---\n")
fig.text(0.02, 0.975, title, fontsize=19, fontweight="bold", va="top")
fig.text(0.02, 0.94, sub, fontsize=12.5, color=GREY, va="top", linespacing=1.4)
fig.text(0.02, 0.012, foot.strip(), fontsize=10.5, color=GREY, va="bottom", linespacing=1.4)
fig.savefig(dst, facecolor="white")
