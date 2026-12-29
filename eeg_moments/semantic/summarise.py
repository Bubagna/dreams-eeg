"""All numbers from the saved scores. Usage: summarise.py RUN_DIR   (holds sub-01, sub-02); writes RUN_DIR/summary.json"""
import json
import sys
from pathlib import Path

from sem import *

run, NB = Path(sys.argv[1]), 10000
Y, MOT, (CAT, SCENE) = np.load(ROOT / "targets/semantic.npy").astype(float)[:N_TRAIN], motion_features()[:N_TRAIN], categories()
CAT, SCENE = CAT[:N_TRAIN], SCENE[:N_TRAIN]
IDX = np.random.default_rng(0).integers(0, N_TRAIN, (NB, N_TRAIN))
Z95 = 2.394 + 0.842
unitc = lambda x: unit(x - x.mean(0))
SIM = {"motion": unitc(MOT) @ unitc(MOT).T, "text": unitc(Y) @ unitc(Y).T}


def summary(v, f=lambda b: b):
    """v: one value per video (NaN = not defined)."""
    b = np.nanmean(v[IDX], 1)
    m = float(np.nanmean(v))
    return dict(value=m, ci=[float(q) for q in np.percentile(b, [2.5, 97.5])], se=float(b.std()), smallest_visible=float(0.5 + Z95 * b.std()))


def per_video(s, fold, f=None):
    """Mean over partitions of the percentile rank of every video. f(scores, held-out rows) gives one value per row."""
    v = np.full((len(s) // K, N_TRAIN), np.nan)
    for i, q in enumerate(s):
        va = np.flatnonzero(fold[i // K] == i % K)
        v[i // K, va] = diag_pct(q.astype(np.float64)) if f is None else f(q.astype(np.float64), va)
    with np.errstate(invalid="ignore"):
        return np.nanmean(v, 0)


def among(select):
    """Percentile rank of the right candidate against the wrong ones chosen by select(va) -> bool matrix."""
    def f(q, va):
        m = select(va) & ~np.eye(len(va), dtype=bool)
        d, n = np.diag(q)[:, None], m.sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(n > 0, (((q < d) + 0.5 * (q == d)) * m).sum(1) / n, np.nan)
    return f


def nearest(kind, k=20, far=False):
    def f(va):
        s = SIM[kind][np.ix_(va, va)].copy()
        np.fill_diagonal(s, -np.inf if not far else np.inf)
        o = np.argsort(s if far else -s, 1)[:, :k]
        m = np.zeros(s.shape, bool)
        np.put_along_axis(m, o, True, 1)
        return m
    return f


def category_auc(s, fold, n_boot=2000):
    """AUC of every category, mean over folds and partitions, bootstrap over videos (weights)."""
    w = np.stack([np.bincount(i, minlength=N_TRAIN) for i in IDX[:n_boot]]).astype(np.float32)
    val, bs = np.zeros((len(s), CAT.shape[1])), np.zeros((n_boot, CAT.shape[1]))
    for i, p in enumerate(s):
        va = np.flatnonzero(fold[i // K] == i % K)
        for c in range(CAT.shape[1]):
            y = CAT[va, c]
            C = (p[y, c][:, None] > p[~y, c][None]).astype(np.float32)
            val[i, c] = C.mean()
            a, b = w[:, va[y]], w[:, va[~y]]
            bs[:, c] += np.nan_to_num(((a @ C) * b).sum(1) / (a.sum(1) * b.sum(1)), nan=0.5) / len(s)
    one = lambda m, b: dict(value=float(m), ci=[float(q) for q in np.percentile(b, [2.5, 97.5])], se=float(b.std()), smallest_visible=float(0.5 + Z95 * b.std()))
    return {"mean": one(val.mean(), bs.mean(1)), **{n: one(val[:, c].mean(), bs[:, c]) for c, n in enumerate(categories_names)}}


from categories import NAMES as categories_names  # noqa: E402

out, pvals = {}, {}
for sub in (1, 2):
    d = run / f"sub-{sub:02}"
    s, nul, info = np.load(d / "scores.npz"), np.load(d / "null.npz"), json.load(open(d / "info.json"))
    fold, r = nul["folds"], {}
    V = {k: per_video(s[k], fold) for k in s.files if not k.endswith("categories")}
    r["rank"] = {k: summary(v) for k, v in V.items()}
    r["auc"] = {k: category_auc(s[k], fold) for k in s.files if k.endswith("categories")}
    r["r2"] = {k: [float(np.mean(v)), float(np.min(v)), float(np.max(v))] for k, v in info["r2"].items()}
    r["leak_uV"] = info["leak_uV"]
    # fraction kept without motion, paired
    r["kept"] = {}
    for k in ("early raw", "early poly+eyes", "sustained raw", "sustained poly+eyes"):
        for name, a, b in (("targets", f"{k} | semantic - motion", f"{k} | semantic"), ("targets and EEG", f"{k}, EEG - motion | semantic - motion", f"{k} | semantic")):
            if a in V:
                x, y = V[a][IDX].mean(1) - 0.5, V[b][IDX].mean(1) - 0.5
                r["kept"][f"{k}, {name}"] = dict(value=float((V[a].mean() - 0.5) / (V[b].mean() - 0.5)), ci=[float(q) for q in np.percentile(x / y, [2.5, 97.5])], diff=summary(V[a] - V[b]))
    r["kept"]["check: human - frame"] = dict(value=float((V["early raw | human - frame"].mean() - 0.5) / (V["early raw | human"].mean() - 0.5)))
    # matched candidates
    rng = np.random.default_rng(3)
    ran = {tuple(np.flatnonzero(fold[i // K] == i % K)): rng.random((200, 200)) for i in range(fold.shape[0] * K)}

    def random20(va):
        q = ran[tuple(va)].copy()
        np.fill_diagonal(q, 2)
        return q <= np.sort(q, 1)[:, 19:20]

    same = lambda va: (SCENE[va][:, None] == SCENE[va][None]) & (SCENE[va] >= 0)[:, None]
    other = lambda va: (SCENE[va][:, None] != SCENE[va][None]) & (SCENE[va] >= 0)[:, None] & (SCENE[va] >= 0)[None]
    sets = {"20 nearest in motion": nearest("motion"), "20 random": random20, "20 farthest in motion": nearest("motion", far=True), "20 nearest in text": nearest("text"),
            "same scene class": same, "other scene class": other}
    r["candidates"] = {}
    for k in ("early raw | semantic", "early raw | semantic - motion", "sustained poly+eyes | semantic", "sustained poly+eyes | semantic - motion"):
        A = {n: per_video(s[k], fold, among(f)) for n, f in sets.items()}
        r["candidates"][k] = {n: summary(v) for n, v in A.items()}
        r["candidates"][k]["nearest in motion - random"] = summary(A["20 nearest in motion"] - A["20 random"])
        r["candidates"][k]["other - same scene class"] = summary(A["other scene class"] - A["same scene class"])
    r["paired"] = {f"{a} - {b}": summary(V[a] - V[b]) for a, b in (("sustained poly+eyes | semantic", "sustained eyes only | semantic"), ("sustained raw | semantic", "sustained poly+eyes | semantic"),
                                                                 ("sustained eyes | semantic", "sustained eyes only | semantic"))}
    r["primary"] = {}
    for n, m in (("A", r["rank"]["early raw | semantic - motion"]), ("B1", r["rank"]["sustained poly+eyes | semantic"]), ("B2", r["auc"]["sustained poly+eyes | categories"]["mean"])):
        p = float((1 + (nul[n] >= m["value"]).sum()) / (1 + len(nul[n])))
        r["primary"][n] = dict(**m, p=p, null_mean=float(nul[n].mean()), null_sd=float(nul[n].std()), null_max=float(nul[n].max()))
        pvals[(sub, n)] = p
    if (d / "explore.npz").exists():
        e = np.load(d / "explore.npz")
        r["identity"] = {k: summary(e[k]) for k in e.files if k.startswith("identity")}
        r["sliding"] = {k: [summary(v) for v in e[k].mean(1)] for k in e.files if k.startswith("sliding ") and k != "sliding starts"}
        r["silent"] = json.load(open(d / "explore.json"))
        for k in r["silent"]:
            v = e[k]
            r["silent"][k]["ci"] = np.percentile(v[np.random.default_rng(0).integers(0, 32, (NB, 32))].mean(1), [2.5, 97.5]).tolist()
    out[f"sub-{sub:02}"] = r
    out.setdefault("_v", []).append(V)
worst = 0
for i, (k, p) in enumerate(sorted(pvals.items(), key=lambda q: q[1])):
    worst = max(worst, min(1, p * (len(pvals) - i)))
    out[f"sub-{k[0]:02}"]["primary"][k[1]]["p_holm"] = worst
V = out.pop("_v")
out["mean of the subjects"] = {k: summary((V[0][k] + V[1][k]) / 2) for k in V[0]}
json.dump(out, open(run / "summary.json", "w"), indent=1)

f = lambda m: f"{m['value']:.3f} [{m['ci'][0]:.3f}, {m['ci'][1]:.3f}]"
for sub in ("sub-01", "sub-02"):
    r = out[sub]
    print("\n" + "=" * 20, sub)
    for n, m in r["primary"].items():
        print("PRIMARY", n, f(m), f"p {m['p']:.4f} Holm {m['p_holm']:.4f} null {m['null_mean']:.3f} sd {m['null_sd']:.4f} smallest visible {m['smallest_visible']:.3f}")
    print("R2", {k: [round(x, 4) for x in v] for k, v in r["r2"].items()}, "\nleak", r["leak_uV"])
    for part in ("rank", "kept", "paired", "identity"):
        print("--", part)
        for k, m in r.get(part, {}).items():
            print(f"{k:58s}", f(m) if "ci" in m else round(m["value"], 3))
    for k, m in r["candidates"].items():
        print("-- candidates", k, {n: f(q) for n, q in m.items()})
    for k, m in r["auc"].items():
        print(f"{k:45s}", f(m["mean"]), {n: round(q["value"], 3) for n, q in m.items() if n != "mean"})
    print("silent", r.get("silent"))
    for k, v in r.get("sliding", {}).items():
        print(k, [round(q["value"], 3) for q in v])
