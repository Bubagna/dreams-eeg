"""Figure 28, same style as ../pair/figure_pair.py. Usage: figure_v2.py RESULTS_DIR OUT_FILE"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

d, dst = Path(sys.argv[1]), Path(sys.argv[2])
A, C, K, TH = (json.load(open(d / f)) for f in ("align_new.json", "confirm.json", "picture_clock.json", "theme.json"))
BLUE, ORANGE, INK, GREY, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "Arial", "font.size": 12, "text.color": INK, "axes.labelcolor": GREY, "xtick.color": INK, "ytick.color": INK,
                     "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False, "savefig.dpi": 170})
it = lambda v, n=1: f"{v:.{n}f}".replace(".", ",")
fig = plt.figure(figsize=(15, 13.2))
fig.text(.05, .965, "CineBrain, file corretti del 23 dicembre: la stagione 9 torna con il suono, la 7 solo con un ritardo", fontsize=18, fontweight="bold")
fig.text(.05, .938, "In tutte le stagioni, però, le clip video avanzano un po' meno di 4 secondi e restano indietro rispetto all'EEG. Soggetto 1, salvo dove indicato.", fontsize=13, color=GREY)

# A. main planned result
ax = fig.add_axes((.09, .50, .37, .375))
r = {q["name"]: q["episodes"] for q in A["reports"]}
eps = r["Season 9, decoder A"] + r["S09E09-10, fixed check, decoder A"] + r["Season 7, decoder A"]
y = np.r_[np.arange(10), np.arange(10) + 11]
for yy, q in zip(y, eps):
    ax.plot([q["best_other_z"], q["z"]], [yy, yy], color=GRID, lw=2, zorder=1)
    ax.plot(q["best_other_z"], yy, "o", ms=8, color="#b0b0b0", mec="white", mew=1.2, zorder=3)
    ax.plot(q["z"], yy, "o", ms=10, color=BLUE, mec="white", mew=1.5, zorder=4)
ax.set_yticks(y, [q["episode"] for q in eps], fontsize=10.5), ax.set_ylim(21, -1), ax.set_xlim(0, 6)
ax.grid(axis="x", color=GRID, lw=.8), ax.set_axisbelow(True), ax.tick_params(length=0)
ax.set_xlabel("Forza della corrispondenza all'orario dichiarato (z)")
ax.plot([], [], "o", ms=10, color=BLUE, label="suono della puntata giusta"), ax.plot([], [], "o", ms=8, color="#b0b0b0", label="la migliore fra le puntate sbagliate")
ax.legend(loc="lower left", bbox_to_anchor=(-.02, .995), ncol=2, frameon=False, fontsize=11, handletextpad=.2, columnspacing=1.2)
ax.set_title("1. File nuovi, orario dichiarato dagli autori", loc="left", fontsize=13.5, pad=30, fontweight="bold")

# B. shifts of the two subjects
ax = fig.add_axes((.57, .50, .40, .375))
get = lambda s: {q["episode"]: q["15s"] for q in C[f"subject {s}"]["episodes"]}
S = {1: get(1), 2: get(2)}
names = [f"S09E{i:02d}" for i in range(1, 9)] + [f"S07E{i:02d}" for i in range(1, 11)]
y = np.r_[np.arange(8), np.arange(10) + 9]
ax.axvline(0, color=GREY, lw=1, ls=(0, (4, 3)), zorder=1)
for yy, n in zip(y, names):
    for s, col, dy in ((1, BLUE, -.17), (2, ORANGE, .17)):
        if n not in S[s]:
            ax.text(3.2, yy + dy, "sogg. 2 escluso: orario sbagliato nel registro", fontsize=9, color=GREY, va="center", ha="right")
            continue
        z, lag, p = S[s][n]
        if -1.2 < lag < 3.2:
            ax.plot(lag, yy + dy, "o", ms=9, mfc=col if p < .05 else "white", mec=col, mew=1.8, zorder=4)
ax.set_yticks(y, names, fontsize=10.5), ax.set_ylim(20, -1), ax.set_xlim(-1.2, 3.2), ax.set_xticks(range(-1, 4))
ax.grid(axis="x", color=GRID, lw=.8), ax.set_axisbelow(True), ax.tick_params(length=0)
ax.set_xlabel("Ritardo dell'EEG rispetto al suono con la corrispondenza migliore (secondi)")
for lab, kw in (("soggetto 1", dict(color=BLUE)), ("soggetto 2", dict(color=ORANGE)), ("picco debole", dict(mfc="white", mec=GREY, mew=1.8, color=GREY))):
    ax.plot([], [], "o", ms=9, ls="", label=lab, **kw)
ax.legend(loc="lower left", bbox_to_anchor=(-.02, .995), ncol=3, frameon=False, fontsize=11, handletextpad=.2, columnspacing=1.2)
ax.set_title("2. EEG grezzo: nella stagione 7 il ritardo cambia con la puntata", loc="left", fontsize=13.5, pad=30, fontweight="bold")
ax.text(3.2, 19.75, "Non disegnati: 4 picchi deboli del soggetto 2, fuori da questo intervallo", fontsize=9.5, color=GREY, ha="right", va="bottom")

# C. clock scan
ax = fig.add_axes((.09, .075, .37, .325))
n, v = [q["N"] for q in K["clock"]], [q["z0"] for q in K["clock"]]
ax.plot(n, v, color=BLUE, lw=2, zorder=3), ax.plot(95, max(v), "o", ms=10, color=BLUE, mec="white", mew=1.5, zorder=4)
ax.axvline(96, color=GREY, lw=1, ls=(0, (4, 3)), zorder=1)
ax.text(94.8, max(v), "95 fotogrammi = 3,96 s", va="center", ha="right", fontsize=12, fontweight="bold", bbox=dict(fc="white", ec="none", pad=2), zorder=5)
ax.text(96.1, 11, "96 fotogrammi = 4,00 s,\nla durata dichiarata", va="center", fontsize=11, color=GREY)
ax.set_xlim(92, 100), ax.set_ylim(-3, 22), ax.grid(axis="y", color=GRID, lw=.8), ax.set_axisbelow(True), ax.tick_params(length=0)
ax.set_xlabel("Fotogrammi di film coperti da una clip video"), ax.set_ylabel("Accordo fra movimento e suono (z)")
ax.set_title("3. Quanto dura davvero una clip video (stagione 9, senza EEG)", loc="left", fontsize=13.5, pad=12, fontweight="bold")

# D. drift
ax = fig.add_axes((.57, .075, .40, .325))
i = np.arange(271)
ax.plot(i * 4 / 60, i * (4 - 95 * 1001 / 24000), color=BLUE, lw=2.5, zorder=3)
t = np.array([[TH["S09E04"][f"S09E{k:02d}"][4], TH["S09E04"][f"S09E{k:02d}"][5]] for k in range(1, 11)])
off = np.mean(t[:, 1] - t[:, 0] * 4 * 24000 / 1001 / 95)
ax.plot(t[:, 0] / 60, t[:, 1] - t[:, 0] - off, "o", ms=8, color=ORANGE, mec="white", mew=1.2, zorder=4)
ax.axhline(4, color=GREY, lw=1, ls=(0, (4, 3)), zorder=1)
ax.text(.1, 4.15, "una clip intera", fontsize=11, color=GREY, va="bottom")
ax.text(15.4, 9.3, "circa 10 s a fine puntata", ha="right", va="center", fontsize=12, fontweight="bold")
ax.annotate("misurato sulla sigla,\n10 puntate", (t[:, 0].max() / 60, 2.05), (5.2, 1.0), fontsize=11, color=INK, va="center", arrowprops=dict(arrowstyle="-", color=GREY, lw=1))
ax.set_xlim(0, 18.2), ax.set_ylim(0, 11), ax.set_xticks(range(0, 19, 3)), ax.grid(axis="y", color=GRID, lw=.8), ax.set_axisbelow(True), ax.tick_params(length=0)
ax.set_xlabel("Minuto della puntata"), ax.set_ylabel("Ritardo delle immagini sull'EEG (secondi)")
ax.set_title("4. Se si abbina una clip ogni 4 s di EEG, l'errore cresce", loc="left", fontsize=13.5, pad=12, fontweight="bold")
fig.savefig(dst, facecolor="white")
