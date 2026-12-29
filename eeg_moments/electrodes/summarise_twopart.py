"""Numbers of amendment 1 (exploratory). Usage: summarise_twopart.py RUN_DIR"""
import contextlib
import io
import json
import runpy
import sys
from pathlib import Path

import numpy as np

with contextlib.redirect_stdout(io.StringIO()):
    g = runpy.run_path(str(Path(__file__).with_name("summarise_elec.py")))
run, get, family, t_interval, WB, pct = (g[k] for k in ("run", "get", "family", "t_interval", "WB", "pct"))
T = [np.load(run / f"sub-{s:02}/twopart.npz") for s in range(1, 7)]
two, COND, out = T[0]["layouts"].tolist(), ("averaged", "single"), {}
for i, w in enumerate(("first", "late")):
    X = {}
    for j, k in enumerate(two):
        X[k, "averaged"] = np.array([z["avg"][i, j].mean(0) for z in T])
        X[k, "single"] = np.array([np.bincount(z["trial_video"], z["trial"][i, j].mean(0), 1000) / np.bincount(z["trial_video"]) for z in T])
    for n in (32, 16, 8):
        for c in COND:
            X[f"posterior {n}", c] = get(w, c, f"posterior {n}", "Fz")
    names = [f"{p} {n}" for p in ("spread", "posterior") for n in (64, 32, 16, 8)]
    A, B90, B75 = (family({f"{k} | {c}": X[k, c] - q * X["full 127", c] for c in COND for k in names}, 0.5 * (1 - q)) for q in (1, 0.9, 0.75))
    gain = family({f"{k} | {c}": X[k, c] - get(w, c, k, "Fz") for c in COND for k in two})
    o = out[w] = dict(loss=A, at_least_90=B90, at_least_75=B75, gain_over_one_ridge=gain, values={}, verdict={}, kept={}, chosen_lambda={})
    print(f"\n===== {w}, two-part ridge")
    for c in COND:
        f = X["full 127", c]
        for k in ["full 127"] + names:
            m = o["values"][f"{k} | {c}"] = dict(value=float(X[k, c].mean()), ci=pct(X[k, c].mean(0) @ WB.T), subjects=X[k, c].mean(1).tolist())
            line = f"{c:9s} {k:13s} {m['value']:.3f} [{m['ci'][0]:.3f}, {m['ci'][1]:.3f}]"
            if k in names:
                n = f"{k} | {c}"
                a, h, q = A[n], B90[n], B75[n]
                v = o["verdict"][n] = ("enough" if h["simultaneous"][0] > 0 and h["t_interval"][0] > 0 else "relevant loss" if q["simultaneous"][1] < 0 and q["t_interval"][1] < 0 else "loss, size in between" if a["simultaneous"][1] < 0 else "undecided")
                kept = (X[k, c].mean(0) @ WB.T - 0.5) / (f.mean(0) @ WB.T - 0.5)
                o["kept"][n] = [float((X[k, c].mean() - 0.5) / (f.mean() - 0.5)), *pct(kept)]
                line += f" loss {a['value']:+.4f} sim [{a['simultaneous'][0]:+.3f}, {a['simultaneous'][1]:+.3f}] t [{a['t_interval'][0]:+.3f}, {a['t_interval'][1]:+.3f}] visible {a['visible']:.4f} kept {o['kept'][n][0]:.2f} [{o['kept'][n][1]:.2f}, {o['kept'][n][2]:.2f}] | {v.upper()} | {np.round(a['subjects'], 3)}"
            print(line)
    for k, a in gain.items():
        print(f"two-part minus one ridge {k:25s} {a['value']:+.4f} sim [{a['simultaneous'][0]:+.3f}, {a['simultaneous'][1]:+.3f}] {np.round(a['subjects'], 3)}")
    for j, k in enumerate(two):
        for q, c in ((0, "averaged"), (2, "single")):
            v = np.concatenate([z["chosen"][i, j, :, q] for z in T])
            o["chosen_lambda"][f"{k} | {c}"] = {str(l): round(float((v == l).mean()), 2) for l in np.unique(v)}
    print("chosen lambda, share of folds", o["chosen_lambda"])
json.dump(out, open(run / "summary_twopart.json", "w"), indent=1)
