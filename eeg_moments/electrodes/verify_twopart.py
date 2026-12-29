"""Separate recomputation for amendment 1 from the saved score matrices and trial ranks, and top-10 of 200 as a description. Usage: verify_twopart.py RUN_DIR"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

run = Path(sys.argv[1])
ref, rng = json.load(open(run / "summary_twopart.json")), np.random.default_rng(99)
draw, V, top = rng.integers(0, 1000, (4000, 1000)), {}, {}
fixed = ["full 127"] + [f"{p} {n}" for p in ("spread", "posterior") for n in (64, 32, 16, 8)]
for k in range(1, 7):
    T, R, S = (np.load(run / f"sub-0{k}/{f}.npz") for f in ("twopart", "ranks", "scores"))
    F, tv = R["folds"], T["trial_video"]
    src = {f"two {n}": (T["score"], j) for j, n in enumerate(T["layouts"])} | {n: (S["score"], j) for j, n in enumerate(fixed)}
    for w, W in enumerate(("first", "late")):
        for n, (X, j) in src.items():
            v, t = np.zeros((5, 1000)), []
            for i in range(25):
                r = rankdata(X[w, j, i], axis=1).diagonal()
                v[i // 5, np.where(F[i // 5] == i % 5)[0]] = (r - 1) / 199
                t.append((r > 190).mean())
            V.setdefault((W, n, "averaged"), []).append(v.mean(0))
            top.setdefault((W, n), []).append(np.mean(t))
        for j, n in enumerate(T["layouts"]):
            a = T["trial"][w, j].mean(0)
            V.setdefault((W, f"two {n}", "single"), []).append(np.array([a[tv == q].mean() for q in range(1000)]))
        t1 = []
        for j, n in enumerate(fixed):  # single viewing, saved matrices of partition 0
            hit = np.zeros(len(tv))
            for f in range(5):
                va = np.where(F[0] == f)[0]
                o = np.where(np.isin(tv, va))[0]
                hit[o] = rankdata(S["score1"][w, j, o], axis=1)[np.arange(len(o)), np.searchsorted(va, tv[o])] > 190
            top.setdefault((W, n + " single"), []).append(np.mean([hit[tv == q].mean() for q in range(1000)]))
for W in ("first", "late"):
    for c in ("averaged", "single"):
        full = np.array(V[W, "two full 127", c])
        for n in ("full 127", "spread 64", "spread 32", "spread 16", "spread 8", "posterior 64"):
            x = np.array(V[W, f"two {n}", c])
            assert abs(x.mean() - ref[W]["values"][f"{n} | {c}"]["value"]) < 1e-6
            if n != "full 127":
                d, a = (x - full).mean(0), ref[W]["loss"][f"{n} | {c}"]
                ci = np.percentile(d[draw].mean(1), [2.5, 97.5])
                assert abs(d.mean() - a["value"]) < 1e-6 and np.abs(ci - a["ci"]).max() < 1.5e-3
print("all equal to summary_twopart.json within the tolerances")
json.dump({" | ".join(k): float(np.mean(v)) for k, v in top.items()}, open(run / "top10.json", "w"), indent=1)
for k, v in top.items():
    if k[0] == "first":
        print("right video among the first 10 of 200 (chance 5 %):", k[1], f"{100 * np.mean(v):.1f} %")
