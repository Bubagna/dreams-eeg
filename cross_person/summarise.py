"""All statistics of the protocol from the saved ranks. Usage: summarise.py RUN_DIR   -> summary.json and a printed table"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import t as T

RUN = Path(sys.argv[1])
SIZES = [0, 104, 313, 626, 1252, 2504, 99999]
LABEL = {0: "0", 104: "10", 313: "30", 626: "60", 1252: "120", 2504: "240", 99999: "all"}
PRIMARY = (104, 313, 626, 1252)
NB = 10000
IDX = np.random.default_rng(0).integers(0, 1000, (NB, 1000))
out = {}


def nets(job, seed=3):
    """model x person x amount x draw x measure x video"""
    f = sorted((RUN / "nets").glob(f"{job}_?_?.npz"))
    z = [np.load(p) for p in f]
    sizes = z[0]["sizes"].tolist()
    R = np.full((2, 6, len(sizes), z[0]["ranks"].shape[2], 3, 1000), np.nan)
    for p, q in zip(f, z):
        R[:, int(p.stem.split("_")[-2]) - 1][..., q["videos"]] = q["ranks"][:, :, :, seed]
    return R, sizes, len(f)


def lin(job):
    z = np.load(RUN / f"linear/{job}.npz")
    return z["ranks"].astype(float), z["sizes"].tolist() if "sizes" in z else None


def cell(R, axis):
    """Mean over draws (and any other axis given)."""
    with np.errstate(all="ignore"):
        import warnings
        warnings.simplefilter("ignore")
        return np.nanmean(R, axis)


def stats(D, null=0.0):
    """D: person x video. p = larger of the t test over people and the bootstrap over videos; the wider interval counts."""
    v = np.nanmean(D, 1)
    n, m = len(v), v.mean()
    se = v.std(ddof=1) / np.sqrt(n)
    pt = float(2 * T.sf(abs(m - null) / se, n - 1))
    g = np.nanmean(D, 0)
    b = np.nanmean(g[IDX], 1)
    sb = b.std()
    lo, hi = np.percentile(b, [2.5, 97.5])
    tail = min((b <= null).mean(), (b >= null).mean())
    pb = float(max(2 * tail, 2 / NB))
    ct = [m - T.ppf(0.975, n - 1) * se, m + T.ppf(0.975, n - 1) * se]
    wide = ct if ct[1] - ct[0] > hi - lo else [lo, hi]
    return dict(value=float(m), people=v.tolist(), ci_people=[float(a) for a in ct], ci_videos=[float(lo), float(hi)], ci=[float(a) for a in wide], p_people=pt, p_videos=pb, p=max(pt, pb),
                positive=int((v > null).sum()), sd=float(v.std(ddof=1)), visible=float((T.ppf(0.975, n - 1) + T.ppf(0.8, n - 1)) * se), se_videos=float(sb))


def holm(p):
    o, q, m = np.argsort(p), np.empty(len(p)), 0
    for i, j in enumerate(o):
        m = max(m, min(1, p[j] * (len(p) - i)))
        q[j] = m
    return q.tolist()


def verdict(r):
    if r["holm"] < 0.05 and r["value"] > 0 and r["positive"] >= 5:
        return "HELPS" + (" (small)" if r["value"] < 0.02 else "")
    if r["holm"] < 0.05 and r["value"] < 0 and r["positive"] <= 1:
        return "HURTS"
    return "NO RELEVANT HELP" if r["ci"][1] < 0.02 else "UNDECIDED"


L, _ = lin("true")
N, _, nf = nets("true")
assert nf == 30
V = {"c": cell(L[0], 2), "d": cell(L[1], 2), "a": cell(N[0], 2), "b": cell(N[1], 2)}  # person x amount x measure x video
M = {"averaged": 0, "one": 1, "quarter": 2}
ALL_MIN = float(np.mean(json.load(open(RUN / "trials_all.json")))) * 5.75 / 60
out["minutes_all"] = ALL_MIN

for name, k in M.items():
    out[f"levels {name}"] = {m: {LABEL[n]: stats(V[m][:, i, k], 0.5) for i, n in enumerate(SIZES) if n or m in "bd"} for m in "abcd"}
    C = {}
    for a, b in (("b", "a"), ("d", "c"), ("d", "b"), ("c", "a")):
        for i, n in enumerate(SIZES):
            if n or b == "b":
                C[f"{a}-{b} {LABEL[n]}"] = stats(V[a][:, i, k] - V[b][:, i, k])
    out[f"contrasts {name}"] = C
C = out["contrasts averaged"]
keys = [f"{x} {LABEL[n]}" for x in ("b-a", "d-c") for n in PRIMARY]
for k, q in zip(keys, holm([C[k]["p"] for k in keys])):
    C[k]["holm"], C[k]["verdict"] = q, None
    C[k]["verdict"] = verdict(C[k])
z = [out["levels averaged"][m]["0"] for m in "bd"]
for r, q in zip(z, holm([r["p"] for r in z])):
    r["holm"] = q

# better pipeline with the others against the better one without, chosen on the group curves
E = {}
for i, n in enumerate(SIZES):
    if n:
        w, wo = max("bd", key=lambda m: V[m][:, i, 0].mean()), max("ac", key=lambda m: V[m][:, i, 0].mean())
        E[LABEL[n]] = dict(stats(V[w][:, i, 0] - V[wo][:, i, 0]), with_others=w, without=wo)
out["envelope"] = E

# ---------- minutes saved
XM = np.log(np.array([1, 10, 30, 60, 120, 240, ALL_MIN]))


def minutes_for(curve, target):
    """curve: rank of the baseline at the seven points of XM. Returns minutes, inf above the last point."""
    y = np.maximum.accumulate(curve)
    if target >= y[-1]:
        return np.inf
    j = int(np.searchsorted(y, target, "right"))
    if j == 0:
        return 1.0
    return float(np.exp(XM[j - 1] + (target - y[j - 1]) / (y[j] - y[j - 1]) * (XM[j] - XM[j - 1])))


def saved(W, k=0, nb=5000):
    """W: dict model -> person x amount x video. Minutes the baselines need for the score of (b) and (d)."""
    rng = np.random.default_rng(7)
    res = {}

    def one(w):
        cur = {m: np.concatenate([[0.5], v]) for m, v in w.items()}
        r = {}
        for base in ("ac", "c", "a"):
            y = np.max([cur[m] for m in base], 0)
            for m in "bd":
                if base == "a" and m == "d" or base == "c" and m == "b":
                    continue
                for i in range(1, 6):
                    r[f"{m} {LABEL[SIZES[i]]} | {base}"] = minutes_for(y, cur[m][i])
        return r
    A = {m: V[m][:, 1:, k] for m in "abcd"}
    obs = one({m: v.mean((0, 2)) for m, v in A.items()})
    B = {q: [] for q in obs}
    for _ in range(nb):
        p, v = rng.integers(0, 6, 6), rng.integers(0, 1000, 1000)
        for q, x in one({m: a.mean(0)[:, v].mean(1) for m, a in ((m, a[p]) for m, a in A.items())}).items():
            B[q].append(x)
    for q, x in obs.items():
        lo, hi = np.percentile(B[q], [2.5, 97.5], method="nearest")
        own = {"10": 10, "30": 30, "60": 60, "120": 120, "240": 240}[q.split()[1]]
        res[q] = dict(minutes=x, ci=[float(lo), float(hi)], allowed=bool(lo > own))
    return res


out["minutes"] = saved(V)
out["minutes one"] = saved(V, 1)

# ---------- controls and secondary analyses
S = {}
for job in ("broken", "before", "wrong", "post", "noeyes", "noeyes_pool", "eyes", "shared", "leak", "unlabelled"):
    R, sizes = lin(job)
    models = "d" if R.shape[0] == 1 else "cd"
    for j, m in enumerate(models):
        for i, n in enumerate(sizes):
            if n or m == "d":
                S[f"{job} {m} {LABEL[n]}"] = stats(cell(R[j, :, i], 1)[:, 0], 0.5)
    if len(models) == 2:
        for i, n in enumerate(sizes):
            if n:
                S[f"{job} d-c {LABEL[n]}"] = stats(cell(R[1, :, i], 1)[:, 0] - cell(R[0, :, i], 1)[:, 0])
    if job in ("wrong", "shared", "leak"):  # against the true run on the same draws
        for i, n in enumerate(sizes):
            j, dr = SIZES.index(n), R.shape[3]
            S[f"{job} minus d {LABEL[n]}"] = stats(cell(R[0, :, i], 1)[:, 0] - cell(L[1, :, j, :dr], 1)[:, 0])
            if n and job == "wrong":
                S[f"wrong minus c {LABEL[n]}"] = stats(cell(R[0, :, i], 1)[:, 0] - cell(L[0, :, j, :dr], 1)[:, 0])
for job in ("broken", "before", "wrong", "noeyes"):
    if not list((RUN / "nets").glob(f"{job}_?_?.npz")):
        continue
    R, sizes, nf = nets(job)
    S[f"nets {job} files"] = nf
    for j, m in enumerate("ab"):
        for i, n in enumerate(sizes):
            if np.isfinite(R[j, :, i]).any():
                S[f"{job} {m} {LABEL[n]}"] = stats(cell(R[j, :, i], 1)[:, 0], 0.5)
                if job == "wrong" and n:
                    S[f"wrong b minus a {LABEL[n]}"] = stats(cell(R[j, :, i], 1)[:, 0] - cell(N[0, :, SIZES.index(n), :1], 1)[:, 0])
for i, n in enumerate(SIZES):  # share of the gain that goes away with the eye signals, same draws
    if n:
        R, _ = lin("noeyes_pool")
        g = lambda R: (cell(R[1, :, i, :5], 1)[:, 0] - cell(R[0, :, i, :5], 1)[:, 0])
        S[f"gain with minus without eyes {LABEL[n]}"] = stats(g(L) - g(R))
if list((RUN / "nets").glob("noeyes_?_?.npz")):
    R, sizes, _ = nets("noeyes")
    for i, n in enumerate(sizes):
        if n:
            S[f"noeyes b-a {LABEL[n]}"] = stats(cell(R[1, :, i], 1)[:, 0] - cell(R[0, :, i], 1)[:, 0])
            S[f"b-a, first draw {LABEL[n]}"] = stats(N[1, :, SIZES.index(n), 0, 0] - N[0, :, SIZES.index(n), 0, 0])
keys = [f"noeyes_pool d-c {LABEL[n]}" for n in PRIMARY]
for k, q in zip(keys, holm([S[k]["p"] for k in keys])):
    S[k]["holm"] = q
R, sizes = lin("stats_only")
for i, n in enumerate(SIZES):
    if n:
        a = cell(R[0, :, i], 1)[:, 0]
        S[f"stats only {LABEL[n]}"], S[f"d minus stats only {LABEL[n]}"] = stats(a, .5), stats(V["d"][:, i, 0] - a)
R, sizes = lin("other_day")
for i, n in enumerate(sizes):
    a = cell(R[:, :, i], 2)[:, :, :, 0]  # model x person x day x video
    for q, day in enumerate(("same days", "other days")):
        S[f"other_day {day} c {LABEL[n]}"], S[f"other_day {day} d {LABEL[n]}"] = stats(a[0, :, q], .5), stats(a[1, :, q], .5)
        S[f"other_day {day} d-c {LABEL[n]}"] = stats(a[1, :, q] - a[0, :, q])
R, _ = lin("new_videos")
a = cell(R, 2)[:, :, 0]
S |= {"new_videos c on B": stats(a[0], .5), "new_videos d seen": stats(a[1], .5), "new_videos d new": stats(a[2], .5), "new_videos new-seen": stats(a[2] - a[1]), "new_videos d new - c": stats(a[2] - a[0])}
R, sizes = lin("number_of_others")
for k in range(5):
    for i, n in enumerate(sizes):
        S[f"others {k + 1} at {LABEL[n]}"] = stats(cell(R[k, :, i], 1)[:, 0], .5)
if (RUN / "linear/pair_to_emd.npz").exists():
    R, sizes = lin("pair_to_emd")
    for i, n in enumerate(sizes):
        a = cell(R[:, :, i], 2)[:, :, 0]
        S[f"PAIR added, d {LABEL[n]}"], S[f"PAIR added, with {LABEL[n]}"], S[f"PAIR added, difference {LABEL[n]}"] = stats(a[0], .5), stats(a[1], .5), stats(a[1] - a[0])
        if n == 0:
            S["PAIR alone 0"] = stats(a[2], .5)
one_seed, _, _ = nets("true", 0)
for j, m in enumerate("ab"):
    S |= {f"one seed {m} {LABEL[n]}": stats(cell(one_seed[j, :, i], 1)[:, 0], .5) for i, n in enumerate(SIZES) if n or m == "b"}
S["draw to draw SD (d-c, group)"] = {LABEL[n]: float(np.nanmean(L[1, :, i, :, 0] - L[0, :, i, :, 0], (0, 2)).std(ddof=1)) for i, n in enumerate(SIZES) if n in PRIMARY}
out["secondary"] = S
json.dump(out, open(RUN / "summary.json", "w"), indent=1)

f = lambda r: f"{r['value']:+.4f} [{r['ci'][0]:+.4f}, {r['ci'][1]:+.4f}] p {r['p']:.4f} ({r['positive']}/6) sd {r['sd']:.4f} visible {r['visible']:.4f} {np.round(r['people'], 3)}"
for name in M:
    print("\n=====", name)
    for m in "acbd":
        print(m, "  ".join(f"{k}: {r['value']:.3f}" for k, r in out[f"levels {name}"][m].items()))
    for k, r in out[f"contrasts {name}"].items():
        print(f"{k:9s}", f(r), f"Holm {r['holm']:.4f} {r['verdict']}" if "holm" in r else "")
print("\n0 minutes", {m: (round(out['levels averaged'][m]['0']['value'], 4), out['levels averaged'][m]['0']['holm'], np.round(out['levels averaged'][m]['0']['people'], 3).tolist()) for m in "bd"})
print("\n===== envelope")
for k, r in E.items():
    print(k, r["with_others"], "-", r["without"], f(r))
for t in ("minutes", "minutes one"):
    print("\n=====", t)
    for k, r in out[t].items():
        print(f"{k:14s} {r['minutes']:.0f} [{r['ci'][0]:.0f}, {r['ci'][1]:.0f}]", "allowed" if r["allowed"] else "NOT allowed")
print("\n===== secondary and controls")
for k, r in S.items():
    print(f"{k:34s}", f(r) if isinstance(r, dict) and "value" in r else r)
