# WARNING (30 Dec 2026): the CineBrain rows of figures 16 and 19 come from wrong pairs of EEG and picture. Use figures_en.py for those two. Video clip i starts at i * 95 * 1001 / 24000 s of film (3.9623 s per clip) and not at 4 * i s. See docs/01-cinebrain-data-check.md.
"""Figures of the EEG Moments test. Usage: figures.py RESULTS_DIR FIGURE_DIR   (RESULTS_DIR holds sub-01/results.json, sub-02/results.json, ...)"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
R = {s: json.load(open(src / f"sub-{s:02}/results.json")) for s in (1, 2) if (src / f"sub-{s:02}/results.json").exists()}
BLUE, ORANGE, AQUA, INK, GREY, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "Arial", "font.size": 12, "text.color": INK, "axes.labelcolor": GREY, "xtick.color": GREY, "ytick.color": INK,
                     "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False, "savefig.dpi": 170})
it = lambda v, d=2: f"{v:.{d}f}".replace(".", ",")
SUBS = {1: ("soggetto 1", BLUE), 2: ("soggetto 2", ORANGE)}


def dots(ax, rows, xlim):
    """rows: (label, {subject: (value, low, high)} or None for a heading)."""
    y = 0
    ticks, labels = [], []
    for label, vals in rows:
        if vals is None:
            y += 0.35
            ax.text(xlim[0], y, label, fontweight="bold", va="center", ha="left", fontsize=12,
                    bbox=dict(fc="white", ec="none", pad=2))
            y += 0.85
            continue
        for k, (s, v) in enumerate(vals.items()):
            yy = y + (k - (len(vals) - 1) / 2) * 0.38
            c = SUBS[s][1] if s in SUBS else GREY
            ax.plot(v[1:], [yy, yy], color=c, lw=2, solid_capstyle="round")
            ax.plot(v[0], yy, "o", ms=8, color=c, mec="white", mew=1.5, zorder=3)
            ax.text(max(v[2], v[0]) + 0.008, yy, it(v[0]), va="center", fontsize=9.5, color=INK, bbox=dict(fc="white", ec="none", pad=0.5))
        ticks.append(y), labels.append(label)
        y += 1
    ax.set_yticks(ticks, labels)
    ax.tick_params(length=0)
    ax.set_ylim(y - 0.3, -0.5)
    ax.set_xlim(*xlim)
    ax.axvline(0.5, color=GREY, lw=1, ls=(0, (4, 3)), zorder=0)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.xaxis.set_major_formatter(lambda v, _: it(v, 1))


def legend(fig, y=0.02, x=0.02, extra=""):
    h = [plt.Line2D([], [], marker="o", ls="-", lw=2, ms=8, color=c, mec="white", label=n) for s, (n, c) in SUBS.items() if s in R]
    fig.legend(handles=h, loc="lower left", bbox_to_anchor=(x, y), ncol=3, frameon=False, fontsize=11)


def val(name):
    out = {}
    for s in R:
        r = R[s][name]
        out[s] = (r["pct"], *r["ci"])
    return out


def header(fig, title, sub):
    fig.text(0.02, 0.975, title, fontsize=16, fontweight="bold", va="top")
    fig.text(0.02, 0.925, sub, fontsize=11, color=GREY, va="top", linespacing=1.4)


# CineBrain, already published in the project notes: rank inside the episode, 95 % block bootstrap interval
CB = json.load(open(src / "cinebrain_reference.json"))
cb = lambda k: {int(s): (v["pct"], *v["ci"]) for s, v in CB[k].items()}

# 16: main result
fig, ax = plt.subplots(figsize=(11, 7.2))
dots(ax, [("EEG Moments: video di 3 s, 24 ripetizioni nel test", None),
          ("Il video si riconosce dall'EEG?\n(sessioni dispari contro pari)", val("identity | EEG 0-3.5 s, odd/even")),
          ("Modello lineare", val("ridge | semantic")),
          ("Encoder come su CineBrain", val("encoder | frozen")),
          ("Encoder corretto\n(tiene l'ordine nel tempo)", val("encoder | repaired")),
          ("CineBrain: serie TV in risonanza, una sola visione", None),
          ("Modello lineare", cb("ridge")),
          ("Encoder", cb("encoder"))], (0.4, 1.06))
ax.set_xlabel("Rango medio del video giusto (0,5 = a caso, 1 = sempre primo)")
header(fig, "Su dati puliti il modello lineare trova il video, il nostro encoder quasi no",
       "Ricerca del video giusto fra 102 mai visti in addestramento, a partire dal solo EEG. I bersagli sono le descrizioni scritte dei video, non i video.\nLa barra è l'intervallo al 95%. Per CineBrain i candidati sono le 269 clip della stessa puntata.")
legend(fig, y=0.005)
fig.subplots_adjust(left=0.27, right=0.97, top=0.82, bottom=0.15)
fig.savefig(dst / "16_eeg_moments_risultato.png")

# 17: controls
fig, ax = plt.subplots(figsize=(11, 8.2))
null = {s: (R[s]["ridge | shuffled training pairs"]["mean"], *R[s]["ridge | shuffled training pairs"]["q"]) for s in R}
dots(ax, [("Riferimento", None), ("Tutto l'EEG", val("ridge | semantic")),
          ("Devono dare il caso", None), ("Coppie mescolate in addestramento", null), ("EEG prima del video (100 ms)", val("ridge | before the onset")),
          ("Quanto spiegano gli occhi", None), ("Solo sguardo e pupilla", val("eyes | semantic")), ("EEG senza la parte prevista dagli occhi", val("ridge | eye signals removed")),
          ("Dove e quando", None), ("18 elettrodi occipitali", val("ridge | occipital")), ("18 elettrodi frontali", val("ridge | frontal")),
          ("Senza il primo secondo", val("ridge | 1.0-3.5 s")),
          ("Solo video senza audio (32 candidati)", val("ridge | silent videos"))], (0.3, 1.0))
ax.set_xlabel("Rango medio del video giusto (0,5 = a caso)")
header(fig, "Controlli sul modello lineare", "Stessa misura della figura 16. Per le coppie mescolate la barra è l'intervallo di 1000 addestramenti, per le altre righe è l'intervallo al 95% sui video.")
legend(fig, y=0.005)
fig.subplots_adjust(left=0.31, right=0.97, top=0.88, bottom=0.12)
fig.savefig(dst / "17_eeg_moments_controlli.png")

# 18: how many repetitions, how many videos
fig, axes = plt.subplots(1, 2, figsize=(12, 6), sharey=True)
ax = axes[0]
reps = [1, 2, 4, 6, 12]
avg = lambda name, k: np.mean([R[s][f"{name} | {k} repetitions"]["pct"] for s in R])
LINES = (("ridge | semantic", BLUE, "Modello lineare"), ("encoder | repaired", AQUA, "Encoder corretto"), ("encoder | frozen", ORANGE, "Encoder come su CineBrain"))
for name, c, lab in LINES:
    y = [avg(name, k) for k in reps]
    ax.plot(range(5), y, "-o", color=c, lw=2, ms=8, mec="white", mew=1.5, label=lab)
    ax.text(4.12, y[-1] + {BLUE: -0.008, AQUA: 0.008}.get(c, 0), it(y[-1]), va="center"), ax.text(-0.12, y[0], it(y[0]), va="center", ha="right")
ax.set_xticks(range(5), reps)
ax.set_xlim(-0.6, 4.6)
ax.set_xlabel("Ripetizioni mediate nel test")
ax.set_title("Quante volte si mostra il video nel test", loc="left", fontsize=12.5)
ax = axes[1]
n = lambda nv, k: np.mean([(1 - (np.mean([r["all_reps"] for r in R[s]["curve"] if (r["model"], r["videos"], r["reps"]) == ("ridge", nv, k)], 0) - 1) / 101).mean() for s in R])
for nv, c in ((250, "#9cc4f3"), (500, "#5b9ee9"), (1000, "#1557a8")):
    ks = [1, 2, 3, 4, 6]
    y = [n(nv, k) for k in ks]
    ax.plot([nv * k for k in ks], y, "-o", color=c, lw=2, ms=8, mec="white", mew=1.5, label=f"{nv} video diversi")
    ax.text(nv * ks[-1] * 1.07, y[-1], it(y[-1]), va="center")
ax.set_xscale("log")
ax.set_xticks([250, 500, 1000, 2000, 3000, 6000], ["250", "500", "1000", "2000", "3000", "6000"])
ax.minorticks_off()
ax.set_xlim(220, 8500)
ax.set_xlabel("Prove di addestramento in tutto (video × ripetizioni)")
ax.set_title("Quanti dati servono per addestrare il modello lineare", loc="left", fontsize=12.5)
for ax in axes:
    ax.axhline(0.5, color=GREY, lw=1, ls=(0, (4, 3)), zorder=0)
    ax.grid(axis="y", color=GRID, lw=0.8), ax.set_axisbelow(True), ax.tick_params(length=0)
    ax.yaxis.set_major_formatter(lambda v, _: it(v, 1))
    ax.legend(frameon=False, loc="upper left", fontsize=11)
lo, hi = axes[0].get_ylim()
axes[0].set_ylim(0.48, hi + 0.3 * (hi - lo))
axes[0].set_ylabel("Rango medio del video giusto")
header(fig, "Ripetizioni e quantità di dati", "Media dei due soggetti. A destra il test usa tutte le ripetizioni; punti con le stesse prove in tutto si confrontano in verticale.")
fig.subplots_adjust(left=0.07, right=0.98, top=0.8, bottom=0.12, wspace=0.06)
fig.savefig(dst / "18_eeg_moments_quanti_dati.png")

# 19: bridge
fig, ax = plt.subplots(figsize=(11, 6.6))
one = lambda name: val(name + " | 1 repetitions")
dots(ax, [("EEG Moments, tutti i dati (circa 6000 prove)", None), ("Lineare, 24 ripetizioni nel test", val("ridge | semantic")), ("Lineare, una sola prova nel test", one("ridge | semantic")),
          ("EEG Moments ridotto a 2000 prove singole, una prova nel test", None), ("Lineare", one("bridge | ridge, 1000 videos x 2")),
          ("Lineare, senza il primo secondo", one("bridge | ridge, 1.0-3.5 s")), ("Lineare impostato come su CineBrain", one("bridge | ridge as on CineBrain")),
          ("Encoder come su CineBrain", one("bridge | encoder, 1000 videos x 2")),
          ("CineBrain: 2152 clip, una prova nel test", None), ("Lineare", cb("ridge")), ("Encoder", cb("encoder"))], (0.4, 1.0))
ax.set_xlabel("Rango medio del video giusto (0,5 = a caso)")
header(fig, "Che cosa resta quando i dati puliti sono pochi come su CineBrain", "Nel secondo gruppo i dati sono gli stessi: cambia il tratto di EEG usato, oppure il modello con le sue impostazioni. La barra è l'intervallo al 95%.")
legend(fig, y=0.005)
fig.subplots_adjust(left=0.31, right=0.97, top=0.88, bottom=0.14)
fig.savefig(dst / "19_eeg_moments_confronto_cinebrain.png")
