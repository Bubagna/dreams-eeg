"""Separate recomputation from the saved score matrices; shares no code with the pipeline or summarise_elec.py. Usage: verify_elec.py RUN_DIR"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

run = Path(sys.argv[1])
ref, rng = json.load(open(run / "summary.json")), np.random.default_rng(4242)
names = ["full 127"] + [f"{p} {n}" for p in ("spread", "posterior") for n in (64, 32, 16, 8)]
wins = ["first", "late"]
A, B, worst = np.zeros((6, 2, 18, 1000)), np.zeros((6, 2, 18, 1000)), 0
for k in range(6):
    S, R = np.load(run / f"sub-0{k + 1}/scores.npz"), np.load(run / f"sub-0{k + 1}/ranks.npz")
    lab, F, tv = [str(c) for c in R["conf"][:18]], R["folds"], R["trial_video"]
    assert lab == [f"{n} | {r}" for r in ("Fz", "average") for n in names]
    score, score1 = S["score"], S["score1"]
    for w in range(2):
        for j in range(18):
            for i in range(25):
                va = np.where(F[i // 5] == i % 5)[0]
                r = (rankdata(score[w, j, i], axis=1)[np.arange(200), np.arange(200)] - 1) / 199
                A[k, w, j, va] += r / 5
        for j in range(9):  # single viewings: matrices saved for partition 0, per-trial ranks for all five
            full = np.zeros(len(tv))
            for f in range(5):
                va = np.where(F[0] == f)[0]
                o = np.where(np.isin(tv, va))[0]
                c = np.array([np.where(va == v)[0][0] for v in tv[o]])
                full[o] = (rankdata(score1[w, j, o], axis=1)[np.arange(len(o)), c] - 1) / 199
            worst = max(worst, np.abs(full - R["trial"][w, j, 0]).max())
        for j in range(18):
            t = R["trial"][w, j].mean(0)
            B[k, w, j] = [t[tv == v].mean() for v in range(1000)]
    print("subject", k + 1, "read", flush=True)
print("largest difference between trial ranks from the matrices and saved trial ranks", worst)
draw = rng.integers(0, 1000, (4000, 1000))
for w, W in enumerate(wins):
    for ri, r in enumerate(("Fz", "average")):
        for c, X in (("averaged", A[:, w, 9 * ri:9 * ri + 9]), ("single", B[:, w, 9 * ri:9 * ri + 9])):
            for j, n in enumerate(names):
                q = ref["values"][f"{W} | {r}"][c][n]
                assert abs(X[:, j].mean() - q["value"]) < 1e-6, (W, r, c, n)
                if j:
                    d = (X[:, j] - X[:, 0]).mean(0)
                    a = ref["families"][f"A | {W} | {r}"][f"{n} | {c}"]
                    ci = np.percentile(d[draw].mean(1), [2.5, 97.5])
                    assert abs(d.mean() - a["value"]) < 1e-6 and np.abs(ci - a["ci"]).max() < 1.5e-3, (ci, a["ci"])
                    assert np.allclose((X[:, j] - X[:, 0]).mean(1), a["subjects"], atol=1e-6)
                    kept = (X[:, j].mean() - 0.5) / (X[:, 0].mean() - 0.5)
                    assert abs(kept - ref["verdicts"][f"{W} | {r}"][f"{n} | {c}"]["kept"]) < 1e-5
                    if ri == 0 and w == 0:
                        print(f"{W} {c:9s} {n:13s} rank {X[:, j].mean():.4f} loss {d.mean():+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}] kept {kept:.3f}")
print("all equal to summary.json within the tolerances")
