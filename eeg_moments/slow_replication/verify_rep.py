"""Separate recomputation of the headline numbers from the raw scores; shares no code with summarise_rep.py. Usage: verify_rep.py RUN_DIR"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu, rankdata

run = Path(sys.argv[1])
ref, rng, keep, nulls, pv = json.load(open(run / "summary.json")), np.random.default_rng(777), {}, {}, {}
names = ["primary", "beyond the tail", "occipital", "parabola", "nonlinear eyes", "before the onset", "preceding trial", "position alone", "leak x1", "eyes alone"]
for k in (1, 2, 3, 4, 5, 6):
    s, z = np.load(run / f"sub-{k:02}/scores.npz"), np.load(run / f"sub-{k:02}/null.npz")
    fold, cat = z["folds"], z["categories"] > 0.5
    assert fold.shape == (5, 1000) and all((np.bincount(f) == 200).all() for f in fold)
    for name in names:
        v = np.full((5, 1000), np.nan)
        for i, m in enumerate(s[name]):
            va = np.where(fold[i // 5] == i % 5)[0]
            for j, row in enumerate(m.astype(float)):
                if np.isfinite(row[j]):
                    c = np.isfinite(row)
                    v[i // 5, va[j]] = (rankdata(row[c])[c[:j].sum()] - 1) / (c.sum() - 1)
        keep[k, name] = v.mean(0)
        q = ref[f"sub-{k:02}"]["rank"][name]
        assert abs(np.nanmean(v.mean(0)) - q["value"]) < 1e-9, (k, name)
        if name in z.files:
            nulls[k, name] = z[name]
            p = (1 + np.sum(z[name] >= np.nanmean(v.mean(0)) - 1e-12)) / 1001
            assert z[name].size == 1000 and abs(p - q["p"]) < 1e-9
    for c, n in ((0, "person"), (2, "animal")):
        a = [mannwhitneyu(m[y & ok, c], m[~y & ok, c]).statistic / ((y & ok).sum() * (~y & ok).sum()) for i, m in enumerate(s["primary | categories"]) for ok in [np.isfinite(m[:, 0])] for y in [cat[np.where(fold[i // 5] == i % 5)[0], c]]]
        assert abs(np.mean(a) - ref[f"sub-{k:02}"]["auc"]["primary"][n]["value"]) < 1e-6
        keep[k, n], nulls[k, n] = np.mean(a), z["primary | categories"][:, c]
for name in names + ["person", "animal"]:
    q = ref["replication"]["auc"]["primary"][name] if name in ("person", "animal") else ref["replication"]["rank"][name]
    v = np.nanmean([keep[k, name] for k in (3, 4, 5, 6)], 0)
    line = [name, round(float(np.mean(v)), 4)]
    assert abs(np.nanmean(v) - q["value"]) < 1e-6
    if np.ndim(v):
        ci = np.percentile([np.nanmean(v[rng.integers(0, 1000, 1000)]) for _ in range(6000)], [2.5, 97.5])
        assert np.abs(ci - q["ci"]).max() < 2e-3
        line.append(ci.round(3).tolist())
    if (3, name) in nulls:
        p = (1 + np.sum(np.mean([nulls[k, name] for k in (3, 4, 5, 6)], 0) >= np.nanmean(v) - 1e-9)) / 1001
        assert abs(p - q["p"]) < 2.1e-3
        line.append(round(float(p), 4))
    print("group", *line)
v = np.nanmean([keep[k, "primary"] for k in (4, 5, 6)], 0)
q = ref["replication without subject 3"]["rank"]["primary"]
p = (1 + np.sum(np.mean([nulls[k, "primary"] for k in (4, 5, 6)], 0) >= np.nanmean(v) - 1e-9)) / 1001
assert abs(np.nanmean(v) - q["value"]) < 1e-6 and abs(p - q["p"]) < 2.1e-3
print("group without subject 3, primary", round(float(np.nanmean(v)), 4), round(float(p), 4))
ps = sorted((ref[f"sub-{k:02}"]["rank"]["primary"]["p"], k) for k in (3, 4, 5, 6))
adj = np.maximum.accumulate([min(1, p * (4 - i)) for i, (p, _) in enumerate(ps)])
assert all(abs(a - ref[f"sub-{k:02}"]["rank"]["primary"]["p_holm"]) < 1e-9 for a, (_, k) in zip(adj, ps))
print("subjects", {k: (round(float(np.nanmean(keep[k, "primary"])), 4), round(float(a), 4)) for a, (_, k) in zip(adj, ps)}, "\nall equal to summary.json within the tolerances")
