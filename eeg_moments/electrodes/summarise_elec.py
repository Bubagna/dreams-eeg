"""All numbers of the protocol. Usage: summarise_elec.py RUN_DIR   (sub-01 ... sub-06); writes RUN_DIR/summary.json"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import t as student

run, N, NB, SUBS = Path(sys.argv[1]), 1000, 10000, range(1, 7)
IDX = np.random.default_rng(0).integers(0, N, (NB, N))
WB = np.stack([np.bincount(i, minlength=N) for i in IDX]) / N
WIN, COND, COUNTS = ("first", "late"), ("averaged", "single"), (64, 32, 16, 8)
EARLIER = {"first": (0.6968, 0.7231, 0.7143, 0.7071, 0.7188, 0.6789), "late": (0.5586, 0.5790, 0.5832, 0.5714, 0.6268, 0.5386)}  # rows "first second" and "primary" of slow_replication/results/summary.json
FULL, REDUCED = "full 127", [f"{p} {n}" for p in ("spread", "posterior") for n in COUNTS]

Z = [np.load(run / f"sub-{s:02}/ranks.npz") for s in SUBS]
conf = Z[0]["conf"].tolist()
V = np.zeros((6, 2, len(conf), 2, N))  # subject, window, layout, condition, video
for k, z in enumerate(Z):
    assert z["conf"].tolist() == conf and z["windows"].tolist() == list(WIN)
    V[k, :, :, 0] = z["avg"].mean(2)
    n = np.bincount(z["trial_video"], minlength=N)
    t = z["trial"].mean(2)
    for w in range(2):
        for j in range(len(conf)):
            V[k, w, j, 1] = np.bincount(z["trial_video"], t[w, j], N) / n
get = lambda w, c, layout, ref: V[:, WIN.index(w), conf.index(f"{layout} | {ref}"), COND.index(c)]  # subject x video

pct = lambda b: [float(q) for q in np.percentile(b, [2.5, 97.5])]
out = {"reproduction": {}, "values": {}, "families": {}, "verdicts": {}, "random": {}, "null": {}, "alpha": {}}
for w in WIN:
    m = get(w, "averaged", FULL, "Fz").mean(1)
    out["reproduction"][w] = dict(new=m.tolist(), earlier=EARLIER[w], largest_difference=float(np.abs(m - EARLIER[w]).max()))
    print("reproduction", w, m.round(4), "largest difference", round(float(np.abs(m - EARLIER[w]).max()), 5))
    assert np.abs(m - EARLIER[w]).max() < 1e-3


def t_interval(x):
    h = student.ppf(0.975, len(x) - 1) * np.std(x, ddof=1) / len(x) ** 0.5
    return [float(np.mean(x) - h), float(np.mean(x) + h)]


def family(rows, null=0.0):
    """rows: name -> subject x video array of a contrast that is linear in the ranks (null: value subtracted). Simultaneous 95 % intervals over the family."""
    g = np.array([a.mean(0) for a in rows.values()])
    est, b = g.mean(1), g @ WB.T
    se = b.std(1)
    c = float(np.quantile(np.abs((b - est[:, None]) / se[:, None]).max(0), 0.95))
    r = {}
    for i, (k, a) in enumerate(rows.items()):
        s = a.mean(1)
        r[k] = dict(value=float(est[i] - null), se=float(se[i]), ci=[float(q - null) for q in np.percentile(b[i], [2.5, 97.5])], simultaneous=[float(est[i] - null - c * se[i]), float(est[i] - null + c * se[i])],
                    visible=float((c + 0.84) * se[i]), subjects=(s - null).tolist(), t_interval=t_interval(s - null), c=c, subject_ci=[pct(a[q] @ WB.T - null) for q in range(6)])
    return r


for ref in ("Fz", "average"):
    for w in WIN:
        tag, L, P = f"{w} | {ref}", {}, {}
        out["values"][tag] = {c: {k: dict(value=float(a.mean()), ci=pct(a.mean(0) @ WB.T), subjects=a.mean(1).tolist(), t_interval=t_interval(a.mean(1))) for k in [FULL] + REDUCED for a in [get(w, c, k, ref)]} for c in COND}
        loss, f90, f75 = ({f"{k} | {c}": get(w, c, k, ref) - q * get(w, c, FULL, ref) for c in COND for k in REDUCED} for q in (1, 0.9, 0.75))
        A, B90, B75 = family(loss), family(f90, 0.05), family(f75, 0.125)  # (rank - 0.5) - q (full - 0.5) = rank - q full - 0.5 (1 - q)
        out["families"][f"A | {tag}"], out["families"][f"at least 90 % | {tag}"], out["families"][f"at least 75 % | {tag}"] = A, B90, B75
        out["families"][f"B | {tag}"] = family({f"{n} | {c}": get(w, c, f"posterior {n}", ref) - get(w, c, f"spread {n}", ref) for c in COND for n in COUNTS})
        for name in loss:
            k, c = name.split(" | ")
            full = get(w, c, FULL, ref).mean(0)
            kept = (get(w, c, k, ref).mean(0) @ WB.T - 0.5) / (full @ WB.T - 0.5)
            a, h, q = A[name], B90[name], B75[name]
            v = ("no verdict (full set not above chance)" if pct(full @ WB.T)[0] <= 0.5 else "enough" if h["simultaneous"][0] > 0 and h["t_interval"][0] > 0 else "relevant loss" if q["simultaneous"][1] < 0 and q["t_interval"][1] < 0
                 else "loss, size in between" if a["simultaneous"][1] < 0 else "undecided")
            out["verdicts"].setdefault(tag, {})[name] = dict(verdict=v, kept=float((get(w, c, k, ref).mean() - 0.5) / (full.mean() - 0.5)), kept_ci=pct(kept),
                                                             kept_subjects=((get(w, c, k, ref).mean(1) - 0.5) / (get(w, c, FULL, ref).mean(1) - 0.5)).tolist())
        print(f"\n===== {tag}   c {A[name]['c']:.2f}")
        for c in COND:
            f = out["values"][tag][c][FULL]
            print(f"{c:9s} {FULL:14s} {f['value']:.3f} [{f['ci'][0]:.3f}, {f['ci'][1]:.3f}] subjects", np.round(f["subjects"], 3))
            for k in REDUCED:
                a, m, v = A[f"{k} | {c}"], out["values"][tag][c][k], out["verdicts"][tag][f"{k} | {c}"]
                h, q = B90[f"{k} | {c}"], B75[f"{k} | {c}"]
                print(f"{c:9s} {k:14s} {m['value']:.3f} [{m['ci'][0]:.3f}, {m['ci'][1]:.3f}] loss {a['value']:+.4f} sim [{a['simultaneous'][0]:+.3f}, {a['simultaneous'][1]:+.3f}] t [{a['t_interval'][0]:+.3f}, {a['t_interval'][1]:+.3f}] visible {a['visible']:.4f} "
                      f"kept {v['kept']:.2f} [{v['kept_ci'][0]:.2f}, {v['kept_ci'][1]:.2f}] | -90%: [{h['simultaneous'][0]:+.3f},{h['simultaneous'][1]:+.3f}] t [{h['t_interval'][0]:+.3f},{h['t_interval'][1]:+.3f}] -75%: [{q['simultaneous'][0]:+.3f},{q['simultaneous'][1]:+.3f}] t [{q['t_interval'][0]:+.3f},{q['t_interval'][1]:+.3f}] | {v['verdict'].upper()} | loss by subject", np.round(a["subjects"], 3))
        for k, a in out["families"][f"B | {tag}"].items():
            print(f"posterior - spread {k:14s} {a['value']:+.4f} sim [{a['simultaneous'][0]:+.3f}, {a['simultaneous'][1]:+.3f}] t [{a['t_interval'][0]:+.3f}, {a['t_interval'][1]:+.3f}] visible {a['visible']:.4f} subjects", np.round(a["subjects"], 3))
print("\n===== random subsets, published reference")
for w in WIN:
    for c in COND:
        for n in COUNTS:
            r = np.array([get(w, c, f"random {n} #{i}", "Fz").mean() for i in range(20)])
            o = {p: float(get(w, c, f"{p} {n}", "Fz").mean()) for p in ("spread", "posterior")}
            out["random"][f"{w} | {c} | {n}"] = dict(values=r.tolist(), mean=float(r.mean()), lowest=float(r.min()), highest=float(r.max()), below={p: int((r < v).sum()) for p, v in o.items()})
            print(f"{w:5s} {c:9s} {n:3d} mean {r.mean():.3f} range {r.min():.3f}-{r.max():.3f} | draws below spread {(r < o['spread']).sum()}, below posterior {(r < o['posterior']).sum()} of 20")
print("\n===== broken pairs, mean of the null over subjects; true value for comparison")
for i, w in enumerate(WIN):
    for j, b in enumerate(Z[0]["broken"].tolist()):
        for q, c in enumerate(COND):
            m = np.array([z["null"][i, j, :, q] for z in Z])
            v, g = get(w, c, *b.split(" | ")).mean(), m.mean(0)
            out["null"][f"{w} | {b} | {c}"] = dict(mean=float(m.mean()), subjects=m.mean(1).tolist(), highest_of_200=float(g.max()), p=float((1 + (g >= v).sum()) / 201))
            print(f"{w:5s} {b:18s} {c:9s} null {m.mean():.4f} by subject {m.mean(1).round(3)} highest {g.max():.3f} true {v:.3f}", "" if 0.49 < m.mean() < 0.51 else "FAILED")
for j, k in enumerate(conf[:18]):
    out["alpha"][k] = {f"{w} | {c}": float(np.median([z["alpha"][i, j, :, q] for z in Z])) for i, w in enumerate(WIN) for q, c in enumerate(COND)}
print("\nmedian alpha", out["alpha"])
json.dump(out, open(run / "summary.json", "w"), indent=1)
