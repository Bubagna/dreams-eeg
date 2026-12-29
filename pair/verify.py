"""Independent recomputation of the headline numbers from the saved similarity matrices only (does not import pair.py). Usage: verify.py"""
import json
from pathlib import Path

import numpy as np
from scipy.stats import ttest_1samp

run = Path.home() / "dreams/runs/pair_transfer"
ref = json.load(open(run / "summary_recall.json"))
for d in ("WW", "RR", "WR", "RW"):
    for f in "VP":
        people = []
        for s in range(1, 21):
            z = np.load(run / f"recall/{s:02}.npz")
            v = []
            for t in range(3):
                S = z[f"sim {d} {f} {t}"].astype(float)
                for k in range(250):
                    if k % 50 >= 3:
                        c = [j for j in range(k // 50 * 50 + 3, k // 50 * 50 + 50) if j != k]
                        v.append(np.mean(S[k, c] < S[k, k]) + 0.5 * np.mean(S[k, c] == S[k, k]))
            people.append(np.mean(v))
        x = np.array(people)
        r = ref["identity"][f"{d} {f}"]
        print(d, f, round(x.mean(), 4), "summary", round(r["value"], 4), "max difference per person", float(np.abs(x - r["people"]).max()).__round__(6), "one-sided t test p", round(float(ttest_1samp(x, .5, alternative="greater").pvalue), 5), "people above 0.5:", int((x > .5).sum()))
