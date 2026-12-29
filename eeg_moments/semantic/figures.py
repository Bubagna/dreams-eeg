"""Figures 20-22. Usage: figures.py RUN_DIR FIGURE_DIR   (RUN_DIR holds summary.json)"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

run, dst = Path(sys.argv[1]), Path(sys.argv[2])
R = json.load(open(run / "summary.json"))
R = {1: R["sub-01"], 2: R["sub-02"]}
BLUE, ORANGE, AQUA, INK, GREY, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "Arial", "font.size": 12, "text.color": INK, "axes.labelcolor": GREY, "xtick.color": GREY, "ytick.color": INK,
                     "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False, "savefig.dpi": 170})
it = lambda v, d=2: f"{v:.{d}f}".replace(".", ",")
SUBS = {1: ("soggetto 1", BLUE), 2: ("soggetto 2", ORANGE)}


def dots(ax, rows, xlim):
    y, ticks, labels = 0, [], []
    for label, vals in rows:
        if vals is None:
            y += 0.35
            ax.text(xlim[0], y, label, fontweight="bold", va="center", ha="left", bbox=dict(fc="white", ec="none", pad=2), zorder=4)
            y += 0.85
            continue
        for k, (s, m) in enumerate(vals.items()):
            yy, c = y + (k - 0.5) * 0.38, SUBS[s][1]
            ax.plot(m["ci"], [yy, yy], color=c, lw=2, solid_capstyle="round")
            ax.plot(m["value"], yy, "o", ms=8, color=c, mec="white", mew=1.5, zorder=3)
            ax.text(m["ci"][1] + 0.008, yy, it(m["value"]), va="center", fontsize=9.5, bbox=dict(fc="white", ec="none", pad=0.5))
        ticks.append(y), labels.append(label)
        y += 1
    ax.set_yticks(ticks, labels)
    ax.tick_params(length=0)
    ax.set_ylim(y - 0.3, -0.5), ax.set_xlim(*xlim)
    ax.axvline(0.5, color=GREY, lw=1, ls=(0, (4, 3)), zorder=1)
    ax.grid(axis="x", color=GRID, lw=0.8), ax.set_axisbelow(True)
    wide = xlim[1] - xlim[0] > 0.3
    ax.set_xticks(np.arange(0.4 if wide else 0.45, xlim[1], 0.1 if wide else 0.05).round(2))
    ax.set_xlim(*xlim)
    ax.xaxis.set_major_formatter(lambda v, _: it(v, 1 if wide else 2))


def header(fig, title, sub, y=0.925):
    fig.text(0.02, 0.975, title, fontsize=16, fontweight="bold", va="top")
    fig.text(0.02, y, sub, fontsize=11, color=GREY, va="top", linespacing=1.4)


def legend(fig):
    h = [plt.Line2D([], [], marker="o", ls="-", lw=2, ms=8, color=c, mec="white", label=n) for n, c in SUBS.values()]
    fig.legend(handles=h, loc="lower left", bbox_to_anchor=(0.02, 0.005), ncol=2, frameon=False, fontsize=11)


rank = lambda k: {s: R[s]["rank"][k] for s in R}
cand = lambda k, n: {s: R[s]["candidates"][k][n] for s in R}
auc = lambda k, n="mean": {s: R[s]["auc"][k][n] for s in R}

# 20: time course
fig, axes = plt.subplots(1, 2, figsize=(12.5, 6.2), sharey=True)
t = np.arange(0, 3.26, 0.1) + 0.125
for ax, s in zip(axes, R):
    for key, c, lab in (("raw", BLUE, "EEG"), ("eyes", AQUA, "EEG senza la parte prevista dagli occhi"), ("eyes only", ORANGE, "Solo sguardo e pupilla")):
        m = R[s]["sliding"][f"sliding {key}"]
        ax.fill_between(t, [q["ci"][0] for q in m], [q["ci"][1] for q in m], color=c, alpha=0.15, lw=0)
        ax.plot(t, [q["value"] for q in m], color=c, lw=2, label=lab)
    ax.axvspan(1.0, 2.9, color="#f4f4f4", zorder=0, lw=0)
    ax.axvline(3.0, color=GREY, lw=1)
    ax.axhline(0.5, color=GREY, lw=1, ls=(0, (4, 3)))
    ax.set_title(f"Soggetto {s}", loc="left", fontsize=12.5, pad=8)
    ax.set_xlabel("Secondi dall'inizio del video (centro di finestre da 0,25 s)")
    ax.set_xlim(0, 3.5), ax.set_ylim(0.44, 0.88), ax.set_yticks([0.5, 0.6, 0.7, 0.8])
    ax.grid(axis="y", color=GRID, lw=0.8), ax.set_axisbelow(True), ax.tick_params(length=0)
    ax.xaxis.set_major_formatter(lambda v, _: it(v, 1)), ax.yaxis.set_major_formatter(lambda v, _: it(v, 1))
    ax.text(1.95, 0.83, "periodo sostenuto\n(1,0-2,9 s)", ha="center", va="center", color=GREY, fontsize=11)
    ax.text(3.03, 0.83, "fine del\nvideo", va="center", color=GREY, fontsize=11)
    ax.text(1.05, 0.488, "caso", color=GREY, fontsize=11, va="center")
axes[0].set_ylabel("Rango medio del video giusto (200 candidati)")
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower left", bbox_to_anchor=(0.02, 0.0), ncol=3, frameon=False, fontsize=11)
header(fig, "Il video si riconosce soprattutto nel primo secondo, poi resta un segnale piccolo", "Modello lineare in validazione incrociata sui 1000 video di addestramento, con i video esclusi a turno. La fascia è l'intervallo al 95% sui video.")
fig.subplots_adjust(left=0.07, right=0.985, top=0.81, bottom=0.19, wspace=0.06)
fig.savefig(dst / "20_eeg_moments_nel_tempo.png")

# 21: motion
E, L = "early raw", "sustained poly+eyes"
fig, ax = plt.subplots(figsize=(11, 9))
dots(ax, [("Primo secondo (0-1,0 s)", None), ("Descrizioni complete", rank(f"{E} | semantic")), ("Descrizioni senza la parte\nprevista dal movimento", rank(f"{E} | semantic - motion")),
          ("Movimento tolto anche dall'EEG", rank(f"{E}, EEG - motion | semantic - motion")),
          ("Periodo sostenuto (1,0-2,9 s), senza occhi e senza parte lenta", None), ("Descrizioni complete", rank(f"{L} | semantic")), ("Descrizioni senza la parte\nprevista dal movimento", rank(f"{L} | semantic - motion")),
          ("Primo secondo, contro 20 soli candidati", None), ("I più simili nel movimento", cand(f"{E} | semantic", "20 nearest in motion")), ("Scelti a caso", cand(f"{E} | semantic", "20 random")),
          ("I più simili nella descrizione", cand(f"{E} | semantic", "20 nearest in text")),
          ("Senza EEG", None), ("Dal solo movimento alla descrizione", rank("motion energy | semantic"))], (0.4, 0.95))
ax.set_xlabel("Rango medio del video giusto (0,5 = a caso, 1 = sempre primo)")
header(fig, "Togliere il movimento non cambia quasi nulla, ma il movimento misurato spiega poco", "Il movimento è la «motion energy» pubblicata: dice solo come cambia dentro i 3 secondi, non quanto ce n'è, e spiega lo 0,03% delle descrizioni.\nLa barra è l'intervallo al 95% sui video.", 0.935)
legend(fig)
fig.subplots_adjust(left=0.29, right=0.97, top=0.88, bottom=0.11)
fig.savefig(dst / "21_eeg_moments_senza_movimento.png")

# 22: the sustained window
FU = {s: json.load(open(run / f"sub-0{s}/followup.json")) for s in R}
fu = lambda k: {s: dict(value=FU[s][k]["rank"], ci=FU[s][k]["ci"]) for s in R}
fig, (ax, bx) = plt.subplots(1, 2, figsize=(14.5, 8.6), width_ratios=(1.15, 1))
dots(ax, [("EEG senza occhi, 1,0-2,9 s", None), ("Senza parabola lenta\n(misura principale)", rank(f"{L} | semantic")), ("Con la parte lenta", fu("eyes removed")), ("Solo il livello medio", fu("mean of the window")),
          ("Senza il livello medio", fu("without its mean")), ("Con la parte lenta, meno ciò che\nprevede il primo secondo", fu("eyes removed, minus what 0-1.0 s predicts")),
          ("Confronti", None), ("Solo sguardo e pupilla", rank("sustained eyes only | semantic")), ("EEG prima del video", rank("before raw | semantic")), ("Perdita simulata del filtro", rank("leak x1 raw | semantic"))], (0.42, 0.68))
ax.set_xlabel("Rango medio del video giusto (0,5 = a caso)"), ax.set_title("Quale video", loc="left", fontsize=12.5)
IT = {"person": "Persone", "child": "Bambini", "animal": "Animali", "vehicle": "Veicoli", "food": "Cibo", "indoor": "Interno", "natural": "Natura all'aperto"}
dots(bx, [("Misura principale (senza parabola)", None), ("Media delle 7 categorie", auc(f"{L} | categories")), ("Con la parte lenta (esplorativo)", None), ("Media delle 7 categorie", auc("sustained eyes | categories"))]
     + [(v, auc("sustained eyes | categories", k)) for k, v in IT.items()], (0.4, 0.78))
bx.set_xlabel("Area sotto la curva ROC (0,5 = a caso)"), bx.set_title("Quale categoria", loc="left", fontsize=12.5)
header(fig, "Dopo il primo secondo resta solo un livello lento, debole", "La misura principale fissata prima è a caso. Le altre righe sull'EEG senza occhi sono esplorative, decise dopo aver visto i risultati.\nA destra: riconoscere una categoria su video mai visti. La barra è l'intervallo al 95% sui video.", 0.93)
legend(fig)
fig.subplots_adjust(left=0.205, right=0.985, top=0.82, bottom=0.12, wspace=0.34)
fig.savefig(dst / "22_eeg_moments_dopo_un_secondo.png")
