"""Are the electrodes where we think they are? Alpha rhythm should be posterior, large slow deflections (blinks) frontal."""
import json

import numpy as np
from scipy.signal import welch

from common import SCRATCH
from cut_plan import PLAN
from cut_response import pos

occ, scalp = np.array(PLAN["occipital"]) - 1, np.arange(60)
for s in ("sub01", "sub02"):
    al, ex, sd = [], [], []
    for e in range(1, 9):
        x = np.load(SCRATCH / f"raw200/{s}_{e}.npz")["obs"]
        f, P = welch(x, 200, nperseg=800)
        band = lambda a, b: P[:, (f >= a) & (f <= b)].mean(1)
        al.append(np.log(band(8, 12) / np.sqrt(band(4, 6.5) * band(15, 20))))
        ex.append(np.percentile(np.abs(x), 99.5, axis=1) / np.median(np.abs(x), axis=1))
        sd.append(np.sqrt([band(1, 4) * 3, band(4, 8) * 4, band(8, 13) * 5, band(13, 20) * 7]))
    al, ex, sd = np.mean(al, 0)[scalp], np.mean(ex, 0), np.mean(sd, 0)
    rest = np.setdiff1d(scalp, occ)
    print(s, "alpha peak ratio: occipital %.2f, others %.2f; six highest E%s; correlation with y %.2f" % (al[occ].mean(), al[rest].mean(), (np.argsort(-al)[:6] + 1).tolist(), np.corrcoef(al, pos[scalp, 1])[0, 1]))
    print("   heavy tails (blinks): six highest E", (np.argsort(-ex)[:6] + 1).tolist(), "occipital %.1f others %.1f" % (ex[occ].mean(), ex[rest].mean()))
    print("   rms uV in 1-4, 4-8, 8-13, 13-20 Hz: occipital", sd[:, occ].mean(1).round(1), "others", sd[:, rest].mean(1).round(1))
q = json.load(open(SCRATCH / "raw200/quality.json"))
for s in ("sub01", "sub02"):
    for k in ("aas", "obs"):
        print(s, k, {m: np.mean([r[k][m] for r in q if r["subj"] == s], 0).round(3).tolist() for m in q[0][k]}, "gain", np.mean([r["gain"] for r in q if r["subj"] == s]).round(3))
