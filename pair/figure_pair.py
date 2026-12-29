"""Figure 25, same style as ../eeg_moments/electrodes/figure_elec.py. Usage: figure_pair.py RESULTS_DIR OUT_FILE"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

d, dst = Path(sys.argv[1]), Path(sys.argv[2])
R, B, T = (json.load(open(d / f)) for f in ("summary_recall.json", "broken_many.json", "explore_trace.json"))
BLUE, ORANGE, INK, GREY, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "Arial", "font.size": 12, "text.color": INK, "axes.labelcolor": GREY, "xtick.color": INK, "ytick.color": GREY,
                     "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False, "savefig.dpi": 170})
it = lambda v, n=3: f"{v:.{n}f}".replace(".", ",")
I = R["identity"]
fig = plt.figure(figsize=(15, 10.6))
rng = np.random.default_rng(3)

ax = fig.add_axes((0.06, 0.07, 0.47, 0.74))
names = {"WW": "Guardare →\nguardare", "RR": "Immaginare →\nimmaginare", "WR": "Guardare →\nimmaginare", "RW": "Immaginare →\nguardare"}
ax.axvspan(1.5, 2.5, color="#f4f4f4", zorder=0, lw=0)
ax.axhline(.5, color=GREY, lw=1, ls=(0, (4, 3)), zorder=1)
ax.text(3.71, .4985, "a caso", ha="right", va="top", fontsize=10.5, color=GREY)
for i, k in enumerate(names):
    for f, col, dx in (("P", BLUE, -.2), ("V", ORANGE, .2)):
        r = I[f"{k} {f}"]
        ax.scatter(i + dx + rng.uniform(-.09, .09, 20), r["people"], s=24, color=col, alpha=.38, lw=0, zorder=2)
        ax.plot([i + dx] * 2, r["ci"], color=INK, lw=3, solid_capstyle="round", zorder=4)
        ax.plot(i + dx, r["value"], "o", ms=10, color=col, mec="white", mew=1.8, zorder=5)
        ax.text(i + dx, max(r["people"]) + .005, it(r["value"]), ha="center", va="bottom", fontsize=11.5, fontweight="bold" if (k, f) == ("WR", "P") else "normal", zorder=6)
ax.set_xticks(range(4), names.values()), ax.set_xlim(-.5, 3.72), ax.set_ylim(.462, .612), ax.set_yticks(np.arange(.48, .611, .02))
ax.yaxis.set_major_formatter(lambda v, _: it(v, 2)), ax.grid(axis="y", color=GRID, lw=.8), ax.set_axisbelow(True), ax.tick_params(length=0)
ax.set_ylabel("Posizione media della clip giusta (0,5 = a caso, 1 = sempre prima)")
ax.set_title("Addestrato su → provato su. Un punto per persona", loc="left", fontsize=13, pad=10)

ax = fig.add_axes((0.755, 0.42, 0.225, 0.39))
bm = np.array([[r[2]["WR P"] for r in B if r[0] == q] for q in range(40)]).mean(1)
p = R["position"]["WR P"]
rows = [("Guardare → immaginare", I["WR P"]["value"], I["WR P"]["ci"], BLUE), ("solo ultimo secondo del ricordo", I["WR P recall second 3"]["value"], I["WR P recall second 3"]["ci"], BLUE),
        ("tolti gli elettrodi vicini agli occhi", I["WR P | ocular removed"]["value"], I["WR P | ocular removed"]["ci"], BLUE),
        ("solo elettrodi vicini agli occhi", I["WR P | ocular only"]["value"], I["WR P | ocular only"]["ci"], GREY), ("clip subito prima e dopo", I["WR P"]["neighbours"], I["WR P"]["neighbours_ci"], GREY),
        ("stesso posto in un altro blocco", p["value"], p["ci"], GREY), ("abbinamenti mescolati (40 volte)", bm.mean(), [bm.mean() - 1.96 * bm.std(ddof=1), bm.mean() + 1.96 * bm.std(ddof=1)], GREY)]
ax.axvline(.5, color=GREY, lw=1, ls=(0, (4, 3)), zorder=1)
for y, (n, v, ci, col) in enumerate(rows):
    ax.plot(ci, [y, y], color=col, lw=2.5, solid_capstyle="round", zorder=3), ax.plot(v, y, "o", ms=9, color=col, mec="white", mew=1.5, zorder=4)
    ax.text(.5222, y, it(v), va="center", ha="right", fontsize=11)
ax.set_yticks(range(len(rows)), [r[0] for r in rows], color=INK), ax.set_ylim(len(rows) - .5, -.6), ax.set_xlim(.4935, .5225)
ax.xaxis.set_major_formatter(lambda v, _: it(v, 2)), ax.set_xticks([.5, .51]), ax.tick_params(length=0), ax.grid(axis="x", color=GRID, lw=.8), ax.set_axisbelow(True)
ax.set_title("Controlli sul passaggio (ritmi del segnale)", loc="left", fontsize=13, pad=10, x=-.92)

ax = fig.add_axes((0.755, 0.07, 0.225, 0.2))
sim = [r[4] for r in T if r[2] == "constant" and r[3] == .1]
ax.axvline(.5, color=GREY, lw=1, ls=(0, (4, 3)), zorder=1)
for y, (k, n) in enumerate((("WR", "Guardare → immaginare"), ("RR", "Immaginare → immaginare"))):
    r, s = I[f"{k} P"], np.mean([q[k] for q in sim])
    ax.plot(r["ci"], [y - .15] * 2, color=BLUE, lw=2.5, solid_capstyle="round", zorder=3), ax.plot(r["value"], y - .15, "o", ms=9, color=BLUE, mec="white", mew=1.5, zorder=4)
    ax.plot(s, y + .2, "D", ms=8, color="white", mec=INK, mew=1.5, zorder=4)
    ax.text(.5325, y - .15, it(r["value"]), va="center", ha="right", fontsize=11), ax.text(.5325, y + .2, it(s), va="center", ha="right", fontsize=11, color=GREY)
ax.set_yticks([0, 1], ["Guardare → immaginare", "Immaginare → immaginare"], color=INK), ax.set_ylim(1.55, -.5), ax.set_xlim(.4935, .533)
ax.xaxis.set_major_formatter(lambda v, _: it(v, 2)), ax.set_xticks([.5, .51, .52]), ax.tick_params(length=0), ax.grid(axis="x", color=GRID, lw=.8), ax.set_axisbelow(True)
ax.set_title("Dati veri e traccia passiva simulata (analisi aggiunta dopo)", loc="left", fontsize=13, pad=10, x=-.92)

fig.text(0.02, 0.978, "Un modello addestrato mentre si guarda funziona anche durante il ricordo, ma appena sopra il caso", fontsize=16, fontweight="bold", va="top")
fig.text(0.02, 0.943, "PAIR, 20 persone, 250 clip di 2 s, tre registrazioni a testa: due per addestrare, la terza per la prova. La clip giusta va trovata fra 47 dello stesso blocco. Barre: intervalli al 95 %.\n"
         "L'effetto può venire dall'immaginazione, ma anche da una traccia rimasta dalla visione: questi dati non permettono di distinguerle.", fontsize=11, color=GREY, va="top", linespacing=1.45)
h = [plt.Line2D([], [], marker="o", lw=0, ms=9, color=BLUE, label="Forza dei ritmi (4-30 Hz)"), plt.Line2D([], [], marker="o", lw=0, ms=9, color=ORANGE, label="Voltaggio medio"),
     plt.Line2D([], [], marker="o", lw=0, ms=9, color=GREY, label="Controllo, atteso a 0,5"), plt.Line2D([], [], marker="D", lw=0, ms=8, color="white", mec=INK, mew=1.5, label="Traccia passiva simulata")]
fig.legend(handles=h, loc="upper left", bbox_to_anchor=(0.012, 0.885), ncol=4, frameon=False, fontsize=11)
fig.savefig(dst)
