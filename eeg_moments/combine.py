"""Mean of the two subjects, video by video (they saw the same 102 videos), and a check of the ranks from the saved scores.

Usage: combine.py RESULTS_DIR
"""
import json
import sys
from pathlib import Path

import numpy as np

from emd import boot, pct, ranks

d = Path(sys.argv[1])
R = [json.load(open(d / f"sub-0{s}/results.json")) for s in (1, 2)]
for s, r in enumerate(R):
    for k, S in np.load(d / f"sub-0{s + 1}/scores.npz").items():
        if len(S) == 102:
            assert abs(pct(np.diag(ranks(S.astype(float))), 102).mean() - r[k]["pct"]) < 2e-3, k
out = {}
for k, a in R[0].items():
    b = R[1].get(k)
    if isinstance(a, dict) and "ranks" in a and len(a["ranks"]) == 102:
        v = (pct(np.array(a["ranks"]), 102) + pct(np.array(b["ranks"]), 102)) / 2
        out[k] = dict(sub01=a["pct"], sub02=b["pct"], mean=float(v.mean()), ci=boot(v), between_video_r=float(np.corrcoef(a["ranks"], b["ranks"])[0, 1]))
curve = lambda r, m, nv, k, w: pct(np.mean([c[w] for c in r["curve"] if (c["model"], c["videos"], c["reps"]) == (m, nv, k)], 0), 102)
for m in ("ridge", "encoder"):
    for w in ("all_reps", "one_rep"):
        for (a, b) in (((1000, 1), (500, 2)), ((1000, 1), (250, 4)), ((1000, 3), (500, 6))):
            v = np.mean([curve(r, m, *a, w) - curve(r, m, *b, w) for r in R], 0)
            out[f"curve {m} {w} {a[0]}x{a[1]} - {b[0]}x{b[1]}"] = dict(mean=float(v.mean()), ci=boot(v))
json.dump(out, open(d / "combined.json", "w"), indent=1)
for k, v in out.items():
    print(f"{k:52s}", " ".join(f"{v[q]:.3f}" for q in ("sub01", "sub02") if q in v), f"mean {v['mean']:.3f} [{v['ci'][0]:.3f}, {v['ci'][1]:.3f}]")
