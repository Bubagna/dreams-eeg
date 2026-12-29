"""Figure 23, same style as ../semantic/figures.py. Usage: figure_rep.py RUN_DIR OUT_FILE TITLE SUBTITLE"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt

R, dst, title, sub = json.load(open(Path(sys.argv[1]) / "summary.json")), Path(sys.argv[2]), sys.argv[3], sys.argv[4].replace("\\n", "\n")
BLUE, ORANGE, INK, GREY, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "Arial", "font.size": 12, "text.color": INK, "axes.labelcolor": GREY, "xtick.color": GREY, "ytick.color": INK,
                     "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False, "savefig.dpi": 170})
it = lambda v, d=2: f"{v:.{d}f}".replace(".", ",")
G, E = R["replication"], R["exploratory"]


def dots(ax, rows, xlim, step):
    y, ticks, labels = 0, [], []
    for label, vals in rows:
        if vals is None:
            y += 0.3
            ax.text(xlim[0], y, label, fontweight="bold", va="center", bbox=dict(fc="white", ec="none", pad=2), zorder=4)
            y += 0.9
            continue
        for k, (m, c, big) in enumerate(vals):
            yy = y + (k - (len(vals) - 1) / 2) * 0.4
            ax.plot(m["ci"], [yy, yy], color=c, lw=3 if big else 2, solid_capstyle="round")
            ax.plot(m["value"], yy, "D" if big else "o", ms=9 if big else 8, color=c, mec="white", mew=1.5, zorder=3)
            ax.text(m["ci"][1] + (xlim[1] - xlim[0]) * 0.015, yy, it(m["value"], 3), va="center", fontsize=10, bbox=dict(fc="white", ec="none", pad=0.5))
        ticks.append(y), labels.append(label)
        y += 1
    ax.set_yticks(ticks, labels), ax.tick_params(length=0)
    ax.set_ylim(y - 0.3, -0.4)
    ax.axvline(0.5, color=GREY, lw=1, ls=(0, (4, 3)), zorder=1)
    ax.grid(axis="x", color=GRID, lw=0.8), ax.set_axisbelow(True)
    ax.set_xticks([round(0.5 + step * i, 3) for i in range(-10, 20) if xlim[0] <= 0.5 + step * i <= xlim[1]])
    ax.set_xlim(*xlim)
    ax.xaxis.set_major_formatter(lambda v, _: it(v))


one = lambda k: [(R[f"sub-{k:02}"]["rank"]["primary"], ORANGE if k < 3 else BLUE, False)]
both = lambda n: [(E["rank"][n], ORANGE, False), (G["rank"][n], BLUE, False)]
cat = lambda n: [(E["auc"]["primary"][n], ORANGE, False), (G["auc"]["primary"][n], BLUE, False)]
fig, (a, b) = plt.subplots(1, 2, figsize=(15, 9.6), width_ratios=(1, 1.15))
dots(a, [("Dove l'indizio era stato trovato", None), ("Soggetto 1", one(1)), ("Soggetto 2", one(2)), ("Replica su persone nuove", None)] + [(f"Soggetto {k}", one(k)) for k in (3, 4, 5, 6)]
     + [("Media dei soggetti 3-6", [(G["rank"]["primary"], BLUE, True)]), ("Senza il soggetto 3\n(sguardo poco affidabile)", [(R["replication without subject 3"]["rank"]["primary"], BLUE, True)])], (0.46, 0.68), 0.05)
a.set_title("Misura principale: EEG da 1,0 a 2,9 s, con la parte lenta, senza occhi", loc="left", fontsize=12.5, pad=10)
a.set_xlabel("Rango medio del video giusto (0,5 = a caso)")
dots(b, [("Che cosa resta togliendo…", None), ("niente (misura principale)", both("primary")), ("ciò che prevede il primo secondo", both("beyond the tail")),
         ("la parte lenta (parabola)", both("parabola")), ("occhi in modo non lineare", both("nonlinear eyes")), ("i canali vicini agli occhi", both("ocular channels removed")),
         ("Finta coda del primo secondo, dopo la stessa rimozione", None), ("primo secondo simulato forte", both("pure tail, beyond the tail")), ("primo secondo simulato debole", both("pure tail gain 2, beyond the tail")),
         ("Controlli", None), ("EEG prima del video", both("before the onset")), ("EEG della prova precedente", both("preceding trial")), ("Solo posizione nella sessione", both("position alone")), ("Perdita simulata dei filtri", both("leak x1")),
         ("Solo sguardo e pupilla", both("eyes alone")), ("Categorie (area sotto la curva ROC)", None), ("Persone", cat("person")), ("Animali", cat("animal"))], (0.46, 0.74), 0.05)
b.set_title("Media per gruppo", loc="left", fontsize=12.5, pad=10)
b.set_xlabel("Rango medio, o area sotto la curva per le categorie (0,5 = a caso)")
fig.text(0.02, 0.975, title, fontsize=16, fontweight="bold", va="top")
fig.text(0.02, 0.935, sub, fontsize=11, color=GREY, va="top", linespacing=1.4)
h = [plt.Line2D([], [], marker="o", ls="-", lw=2, ms=8, color=c, mec="white", label=n) for c, n in ((ORANGE, "Soggetti 1-2, esplorativi"), (BLUE, "Soggetti 3-6, replica"))]
fig.legend(handles=h, loc="lower left", bbox_to_anchor=(0.02, 0.005), ncol=2, frameon=False, fontsize=11)
fig.subplots_adjust(left=0.14, right=0.985, top=0.83, bottom=0.115, wspace=0.5)
fig.savefig(dst)
