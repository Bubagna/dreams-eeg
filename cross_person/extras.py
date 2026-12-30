"""Descriptive numbers for the report (exploratory, no verdict): right video among the first 5 of 200; network gain with and without eyes on the same folds and draw. Usage: extras.py RUN_DIR"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.simplefilter("ignore")
RUN = Path(sys.argv[1])
SIZES, LABEL = [0, 104, 313, 626, 1252, 2504, 99999], ["0", "10", "30", "60", "120", "240", "all"]


def nets(job):
    z = {(P, f): np.load(RUN / f"nets/{job}_{P}_{f}.npz") for P in range(1, 7) for f in range(5) if (RUN / f"nets/{job}_{P}_{f}.npz").exists()}
    q = next(iter(z.values()))
    R = np.full((2, 6, len(q["sizes"]), q["ranks"].shape[2], 1000), np.nan)
    for (P, f), a in z.items():
        R[:, P - 1][:, :, :, a["videos"]] = a["ranks"][:, :, :, 3, 0]
    return R, q["sizes"].tolist()


L = np.load(RUN / "linear/true.npz")["ranks"].astype(float)[:, :, :, :, 0]
N, _ = nets("true")
out = {"first 5 of 200": {}, "network gain, same two folds and draw": {}}
for m, R in (("c", L[0]), ("d", L[1]), ("a", N[0]), ("b", N[1])):
    hit = np.where(np.isnan(R), np.nan, R >= 194.75 / 199)
    out["first 5 of 200"][m] = {k: float(np.nanmean(np.nanmean(hit[:, i], 1))) for i, k in enumerate(LABEL) if np.isfinite(hit[:, i]).any()}
E, sizes = nets("noeyes")
W, _ = nets("wrong")
seen = np.isfinite(E[1, 0, 0, 0])
for i, n in enumerate(sizes):
    j = SIZES.index(n)
    r = {"b with eyes": N[1, :, j, 0][:, seen], "b without": E[1, :, i, 0][:, seen], "b wrong lessons": W[1, :, i, 0][:, seen]}
    if n:
        r |= {"a with eyes": N[0, :, j, 0][:, seen], "a without": E[0, :, i, 0][:, seen]}
    s = {k: v.mean(1) for k, v in r.items()}
    if n:
        s["gain with eyes"], s["gain without"] = s["b with eyes"] - s["a with eyes"], s["b without"] - s["a without"]
    out["network gain, same two folds and draw"][LABEL[j]] = {k: [round(float(v.mean()), 4), np.round(v, 3).tolist()] for k, v in s.items()}
json.dump(out, open(RUN / "extras.json", "w"), indent=1)
print(json.dumps(out, indent=1))
