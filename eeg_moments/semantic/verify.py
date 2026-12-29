"""Separate recomputation of the main numbers from the raw scores; shares no code with sem.py or summarise.py except the category labels stored with the null. Usage: verify.py RUN_DIR"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu, rankdata

run = Path(sys.argv[1])
ref, p, rows = json.load(open(run / "summary.json")), {}, []
for sub in ("sub-01", "sub-02"):
    s, z = np.load(run / sub / "scores.npz"), np.load(run / sub / "null.npz")
    fold, cat, rng = z["folds"], z["categories"] > 0.5, np.random.default_rng(12345)
    assert fold.shape == (5, 1000) and all((np.bincount(f) == 200).all() for f in fold)          # every video held out exactly once per partition
    assert all((np.bincount(f[q * 250:(q + 1) * 250]) == 50).all() for f in fold for q in range(4))

    def rank(name):
        out = np.zeros((5, 1000))
        for i, m in enumerate(s[name]):
            va = np.where(fold[i // 5] == i % 5)[0]
            out[i // 5, va] = [(rankdata(row)[j] - 1) / 199 for j, row in enumerate(m.astype(float))]
        return out.mean(0)

    def interval(v):
        b = [v[rng.integers(0, 1000, 1000)].mean() for _ in range(4000)]
        return np.percentile(b, [2.5, 97.5])

    names = {"A": "early raw | semantic - motion", "B1": "sustained poly+eyes | semantic"}
    val = {k: rank(n) for k, n in names.items()}
    a = [mannwhitneyu(m[cat[va, c], c], m[~cat[va, c], c]).statistic / (cat[va, c].sum() * (~cat[va, c]).sum())
         for i, m in enumerate(s["sustained poly+eyes | categories"]) for va in [np.where(fold[i // 5] == i % 5)[0]] for c in range(7)]
    full = rank("early raw | semantic")
    for k, v, ci in (("A", val["A"].mean(), interval(val["A"])), ("B1", val["B1"].mean(), interval(val["B1"])), ("B2", np.mean(a), None)):
        q = ref[sub]["primary"][k]
        p[sub, k] = (1 + np.sum(z[k] >= v)) / (1 + z[k].size)
        assert z[k].size == 1000 and abs(v - q["value"]) < 1e-3 and abs(p[sub, k] - q["p"]) < 2.1e-3, (sub, k, v, q["value"])
        assert ci is None or np.abs(ci - q["ci"]).max() < 4e-3, (ci, q["ci"])
        # summarise.py averages AUCs in single precision (differences of 1e-6), so a draw of the null can fall on the other side: p may differ by 1/1001
        rows.append((sub, k, round(float(v), 4), None if ci is None else ci.round(3).tolist(), float(p[sub, k])))
    rows.append((sub, "fraction kept", round(float((val["A"].mean() - 0.5) / (full.mean() - 0.5)), 4), ref[sub]["kept"]["early raw, targets"]["value"]))
order = sorted(p, key=p.get)
holm = np.maximum.accumulate([min(1, p[k] * (6 - i)) for i, k in enumerate(order)])
for k, h in zip(order, holm):
    assert abs(h - ref[k[0]]["primary"][k[1]]["p_holm"]) < 1.3e-2
print(*rows, sep="\n")
print("Holm", dict(zip(order, holm.round(4))), "\nall equal to summary.json within the tolerances")
