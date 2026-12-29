"""Summaries of the validation stages. Usage: check.py broken | synthetic | watch"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pair import *  # noqa: E402,F403

stage = sys.argv[1]
load = lambda d: [np.load(RUN / d / f"{s:02}.npz") for s in SUBS]
P = local_perms(10000)


def row(name, X):
    x = np.array([diag_mean(z) for z in X])
    null = clip_perm_null(np.mean(X, 0), P)
    nb = np.array([(diag_mean(z, 1) + diag_mean(z, -1)) / 2 for z in X])
    ci = interval(x)
    p2 = (1 + (null >= x.mean()).sum()) / 10001
    print(f"{name:42} {x.mean():.4f} [{ci[0]:.4f}, {ci[1]:.4f}] people {signflip(x - .5):.4f} clips {p2:.4f} n>.5 {(x > .5).sum():2} neighbours {nb.mean():.4f} (p {signflip(nb - .5):.3f}) null {null.mean():.4f}")


if stage == "broken_many":
    res = json.load(open(RUN / "broken_many.json"))
    for k in res[0][2]:
        X = np.array([[r[2][k] for r in res if r[0] == q] for q in range(40)])
        ps = np.array([signflip(x - .5, 4000) for x in X])
        print(f"{k:16} mean {X.mean():.4f}  SD of the group mean {X.mean(1).std(ddof=1):.4f}  share of p<0.05: {(ps < .05).mean():.3f}  p<0.025: {(ps < .025).mean():.3f}")
elif stage in ("synthetic", "synthetic_drift"):
    res = json.load(open(RUN / f"{stage}.json"))
    for kind, size in sorted({(r[0], r[1]) for r in res}):
        o = [r[3] for r in res if r[0] == kind and r[1] == size]
        print(kind, size)
        for k in o[0]:
            v = np.array([q[k] for q in o])
            if "matched" not in k or "neigh" not in k:
                print(f"   {k:28} {v.mean():.4f}  p {signflip(v - .5):.4f}")
else:
    for d in (stage, stage + "_others"):
        if not (RUN / d).exists():
            continue
        F = load(d)
        print("==", d)
        for k in F[0].files:
            if k.startswith("rank ") and F[0][k].ndim == 3:
                row(k[5:], [f[k] for f in F])
        for k in F[0].files:
            if k.startswith("score ") and F[0][k].ndim == 0:
                v = np.array([float(f[k]) for f in F])
                print(f"{k[6:]:42} {v.mean():.4f}" + (f"  p {signflip(v - .5):.4f}" if "position" in k else f"  range {v.min():.4f} {v.max():.4f}"))
        if d.endswith("_others"):
            for fam in "VP":
                r = np.array([[float(f[f"score rank per recording WW {fam} {t}"]) for t in range(3)] for f in F])
                print("matched-time rank per recording,", fam, "min", r.min(), "below 0.5:", [(i + 1, t + 1, round(float(r[i, t]), 3)) for i, t in np.argwhere(r < .5)])
                B = np.array([[f[f"score blocks WW {fam} {t}"] for t in range(3)] for f in F])
                print("mean similarity, block against template block\n", B.mean((0, 1)).round(4))
                best = B.argmax(-1)
                print("blocks that fit their own template block best:", (best == np.arange(5)).sum(), "of 300; per position", (best == np.arange(5)).sum((0, 1)))
                odd = [(i + 1, t + 1, best[i, t].tolist()) for i in range(20) for t in range(3) if (best[i, t] != np.arange(5)).sum() >= 2]
                print("recordings with two or more blocks elsewhere", odd)
