"""All numbers of the protocol from the saved scores. Usage: summarise_rep.py RUN_DIR   (sub-01 ... sub-06); writes RUN_DIR/summary.json"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import t as student

run, NB, N, K = Path(sys.argv[1]), 10000, 1000, 5
CATS = ("person", "child", "animal", "vehicle", "food", "indoor", "natural")
IDX = np.random.default_rng(0).integers(0, N, (NB, N))
W = np.stack([np.bincount(i, minlength=N) for i in IDX[:2000]]).astype(np.float32)
QUARTER = np.arange(N) // 250
TESTED = ("primary", "beyond the tail", "occipital", "parabola", "nonlinear eyes")
CONTROLS = ("before the onset", "preceding trial", "position alone", "leak x1")
SECONDARY = ("beyond the tail", "person", "animal", "occipital", "parabola", "nonlinear eyes")
REP = (3, 4, 5, 6)


def pct(a, among=None):
    """Percentile rank of the diagonal, ties half, NaN rows and columns ignored; among: allowed candidates."""
    d = np.diag(a)[:, None]
    m = np.isfinite(a) & ~np.eye(len(a), dtype=bool) & (True if among is None else among)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(np.isfinite(d[:, 0]), (((a < d) + 0.5 * (a == d)) * m).sum(1) / m.sum(1), np.nan)


def per_video(s, fold, quarter=False):
    v = np.full((len(s) // K, N), np.nan)
    for n, a in enumerate(s):
        va = np.flatnonzero(fold[n // K] == n % K)
        v[n // K, va] = pct(a.astype(np.float64), QUARTER[va][:, None] == QUARTER[va][None] if quarter else None)
    return v.mean(0)


def interval(b):
    return [float(q) for q in np.percentile(b, [2.5, 97.5])]


def rank_summary(v, null=None):
    b = np.nanmean(v[IDX], 1)
    r = dict(value=float(np.nanmean(v)), ci=interval(b), se=float(b.std()))
    return add_test(r, null)


def add_test(r, null):
    if null is not None:
        r.update(p=float((1 + (null >= r["value"] - 1e-12).sum()) / (1 + len(null))), null_mean=float(null.mean()), null_sd=float(null.std()), smallest_visible=float(0.5 + 2.241 * null.std() + 0.842 * r["se"]))
    return r


def auc_boot(s, fold, cat):
    """AUC of every category, mean over folds and partitions, and its bootstrap over videos."""
    val, bs = np.zeros((len(s), cat.shape[1])), np.zeros((len(W), cat.shape[1]))
    for n, p in enumerate(s):
        va, ok = np.flatnonzero(fold[n // K] == n % K), np.isfinite(p[:, 0])
        va, p = va[ok], p[ok]
        for c in range(cat.shape[1]):
            y = cat[va, c]
            C = (p[y, c][:, None] > p[~y, c][None]).astype(np.float32)
            val[n, c] = C.mean(dtype=np.float64)
            a, b = W[:, va[y]], W[:, va[~y]]
            bs[:, c] += np.nan_to_num(((a @ C) * b).sum(1) / (a.sum(1) * b.sum(1)), nan=0.5) / len(s)
    return val.mean(0), bs


def holm(ps):
    o, worst, out = sorted(ps, key=ps.get), 0, {}
    for i, k in enumerate(o):
        worst = out[k] = max(worst, min(1, ps[k] * (len(o) - i)))
    return out


out, V, NUL, A = {}, {}, {}, {}
subs = [k for k in range(1, 7) if (run / f"sub-{k:02}/scores.npz").exists()]
for k in subs:
    d = run / f"sub-{k:02}"
    s, z, info = np.load(d / "scores.npz"), np.load(d / "null.npz"), json.load(open(d / "info.json"))
    fold, cat = z["folds"], z["categories"] > 0.5
    V[k] = {n: per_video(s[n], fold) for n in s.files if not n.endswith("categories") and not n.startswith("tail")}
    V[k]["same quarter"] = per_video(s["primary"], fold, True)
    T, tail = np.load(d / "tail.npz"), json.load(open(d / "tail.json"))
    for part in ("late", "first second", "beyond the tail"):
        V[k][f"pure tail, {part}"] = np.nanmean(T[part], 0)
        V[k][f"pure tail gain 2, {part}"] = np.nanmean(np.load(d / "tail_grid2.npz")[part], 0)
    V[k]["primary - eyes alone"] = V[k]["primary"] - V[k]["eyes alone"]
    V[k]["beyond the tail - pure tail"] = V[k]["beyond the tail"] - V[k]["pure tail, beyond the tail"]
    V[k]["beyond the tail - pure tail gain 2"] = V[k]["beyond the tail"] - V[k]["pure tail gain 2, beyond the tail"]
    NUL[k] = {n: z[n] for n in z.files if n not in ("folds", "categories")}
    for c, n in enumerate(CATS):
        NUL[k][n] = NUL[k]["primary | categories"][:, c]
    A[k] = {n.split(" | ")[0]: auc_boot(s[n], fold, cat) for n in s.files if n.endswith("categories")}
    r = out[f"sub-{k:02}"] = {"rank": {n: rank_summary(v, NUL[k].get(n)) for n, v in V[k].items()}, "info": {q: info[q] for q in ("preceding", "left out", "leak_uV", "gaze quality")} | {"tail": tail}}
    r["auc"] = {n: {c: add_test(dict(value=float(m[i]), ci=interval(b[:, i]), se=float(b[:, i].std())), NUL[k][c] if n == "primary" else None) for i, c in enumerate(CATS)} for n, (m, b) in A[k].items()}
    r["r2"] = float(np.mean(info["r2"]["late predicted by the first second"]))
    r["gaze"] = {n: float(np.mean(v)) for n, v in info["gaze"].items()}
    r["failed controls"] = [n for n in CONTROLS if r["rank"][n]["p"] < 0.0125 and r["rank"][n]["ci"][0] > 0.5]
for name, group in (("replication", REP), ("replication without subject 3", (4, 5, 6)), ("exploratory", (1, 2))):
    if not all(k in subs for k in group):
        continue
    g = out[name] = {"rank": {}, "auc": {}}
    for n in V[group[0]]:
        if not all(n in V[k] for k in group):
            continue
        g["rank"][n] = rank_summary(np.nanmean([V[k][n] for k in group], 0), np.mean([NUL[k][n] for k in group], 0) if n in NUL[group[0]] else None)
        x = [np.nanmean(V[k][n]) for k in group]
        if len(x) > 2:
            h = student.ppf(0.975, len(x) - 1) * np.std(x, ddof=1) / len(x) ** 0.5
            g["rank"][n]["t interval over subjects"] = [float(np.mean(x) - h), float(np.mean(x) + h)]
    for n in A[group[0]]:
        g["auc"][n] = {}
        for i, c in enumerate(CATS):
            b = np.mean([A[k][n][1][:, i] for k in group], 0)
            g["auc"][n][c] = add_test(dict(value=float(np.mean([A[k][n][0][i] for k in group])), ci=interval(b), se=float(b.std())), np.mean([NUL[k][c] for k in group], 0) if n == "primary" else None)
if "replication" in out:
    g = out["replication"]
    h = holm({k: out[f"sub-{k:02}"]["rank"]["primary"]["p"] for k in REP})
    for k in REP:
        r = out[f"sub-{k:02}"]
        m = r["rank"]["primary"]
        m["p_holm"] = h[k]
        r["succeeds"] = bool(h[k] < 0.05 and m["ci"][0] > 0.5 and not r["failed controls"])
    pick = lambda n: g["auc"]["primary"][n] if n in CATS else g["rank"][n]
    for n, p in holm({n: pick(n)["p"] for n in SECONDARY}).items():
        pick(n)["p_holm"] = p
        pick(n)["succeeds"] = bool(p < 0.05 and pick(n)["ci"][0] > 0.5)
    g["failed controls"] = [n for n in CONTROLS if g["rank"][n]["p"] < 0.05 and g["rank"][n]["ci"][0] > 0.5]
    if g["rank"]["same quarter"]["ci"][0] <= 0.5:
        g["failed controls"].append("same quarter")
    if not all(0.49 < out[f"sub-{k:02}"]["rank"]["primary"]["null_mean"] < 0.51 for k in REP):
        g["failed controls"].append("null mean")
    m, n = g["rank"]["primary"], sum(out[f"sub-{k:02}"]["succeeds"] for k in REP)
    ok = m["p"] < 0.05 and m["ci"][0] > 0.5
    w = out["replication without subject 3"]["rank"]["primary"]
    g["succeeds without subject 3"] = bool(w["p"] < 0.05 and w["ci"][0] > 0.5)
    g["subjects that succeed"] = [k for k in REP if out[f"sub-{k:02}"]["succeeds"]]
    g["verdict"] = "not claimed (a control failed)" if g["failed controls"] and ok else "replicated" if ok and n >= 3 and g["succeeds without subject 3"] else "partly replicated" if ok else "not replicated"
json.dump(out, open(run / "summary.json", "w"), indent=1)

f = lambda m: f"{m['value']:.3f} [{m['ci'][0]:.3f}, {m['ci'][1]:.3f}]" + (f" p {m['p']:.4f}" if "p" in m else "") + (f" Holm {m['p_holm']:.4f}" if "p_holm" in m else "") + (f" null {m['null_mean']:.3f} sd {m['null_sd']:.4f} visible {m['smallest_visible']:.3f}" if "p" in m else "")
for k, r in out.items():
    print("\n" + "=" * 10, k, {q: r[q] for q in ("verdict", "subjects that succeed", "failed controls", "succeeds", "succeeds without subject 3", "r2", "gaze") if q in r})
    if "info" in r:
        print({q: v for q, v in r["info"].items() if q != "tail"}, {q: v for q, v in r["info"]["tail"].items() if q != "reliability"})
    for n, m in r["rank"].items():
        print(f"{n:32s}", f(m), m.get("t interval over subjects", ""))
    for n, m in r["auc"].items():
        for c in (CATS if n == "primary" else ("person", "animal")):
            print(f"AUC {n:20s} {c:8s}", f(m[c]))
