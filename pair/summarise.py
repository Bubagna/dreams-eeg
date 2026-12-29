"""Group results. Usage: summarise.py watch | recall   -> RUN/summary_<stage>.json"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pair import *  # noqa: E402,F403
from scipy.ndimage import label as components

stage = sys.argv[1]
F = [dict(np.load(RUN / stage / f"{s:02}.npz")) for s in SUBS]  # in memory: open files cannot be shared by the workers
G = [dict(np.load(RUN / f"{stage}_others" / f"{s:02}.npz")) for s in SUBS]
P, Y = local_perms(10000), labels()
NPERM = 5000


def identity(X):
    x = np.array([diag_mean(z) for z in X])
    null = clip_perm_null(np.mean(X, 0), P)
    nb = np.array([(diag_mean(z, 1) + diag_mean(z, -1)) / 2 for z in X])
    a, b = signflip(x - .5), float((1 + (null >= x.mean() - 1e-12).sum()) / (len(null) + 1))
    se = x.std(ddof=1) / np.sqrt(20)
    return dict(value=float(x.mean()), ci=interval(x), p_people=a, p_clips=b, p=max(a, b), above=int((x > .5).sum()), people=x.tolist(), smallest_visible=float(.5 + 2.954 * se),
                neighbours=float(nb.mean()), neighbours_ci=interval(nb), neighbours_p=signflip(nb - .5), lags={l: float(np.mean([diag_mean(z, l) for z in X])) for l in range(-5, 6)})


def class_job(a):
    key, target = a
    rng = np.random.default_rng(11)
    y = Y[target]
    # first three trials of a block are not used by class_auc, so labels are permuted among the used trials only
    use = np.flatnonzero(KEEP)
    q = np.tile(y, (NPERM + 1, 1))
    for i in range(NPERM):
        for b in range(5):
            j = use[BLOCK[use] == b]
            q[i + 1, j] = y[rng.permutation(j)]
    A = np.array([np.mean([class_auc(f[f"sim {key} {t}"], q) for t in range(3)], 0) for f in F])
    x, n = A[:, 0], A[:, 1:]
    c = x - n.mean(1)
    a1, b1 = signflip(c), float((1 + (n.mean(0) >= x.mean()).sum()) / (NPERM + 1))
    ci = interval(c)
    return key, target, dict(value=float(x.mean()), null=float(n.mean()), corrected=float(.5 + c.mean()), ci=[.5 + ci[0], .5 + ci[1]], p_people=a1, p_clips=b1, p=max(a1, b1), above=int((c > 0).sum()), people=(.5 + c).tolist())


def clusters(name):
    X = np.array([np.diagonal(f[f"time {name}"], 0, -2, -1).mean((-1, -2)) for f in F]) - .5  # people, train windows, test windows
    n, rng = len(X), np.random.default_rng(4)
    s2 = (X ** 2).sum(0)

    def tmap(m):
        return m / np.sqrt((s2 / n - m ** 2) / (n - 1))

    def mass(t):
        l, k = components(t > 1.729)
        return [float(t[l == i + 1].sum()) for i in range(k)], l
    obs = tmap(X.mean(0))
    m, l = mass(obs)
    null = []
    for _ in range(5000):
        q = mass(tmap(np.tensordot(rng.choice([-1., 1.], n), X, 1) / n))[0]
        null.append(max(q) if q else 0)
    null = np.array(null)
    cl = sorted([dict(mass=v, p=float((1 + (null >= v).sum()) / 5001), cells=int((l == i + 1).sum()), train=[int(z) for z in (np.argwhere(l == i + 1)[:, 0].min(), np.argwhere(l == i + 1)[:, 0].max())],
                      test=[int(z) for z in (np.argwhere(l == i + 1)[:, 1].min(), np.argwhere(l == i + 1)[:, 1].max())]) for i, v in enumerate(m)], key=lambda c: c["p"])[:4]
    R = np.mean([f[f"time {name}"] for f in F], 0).astype(np.float64)
    pm = np.array([R[:, :, np.arange(5)[:, None], np.arange(NT), q].mean((-1, -2)) for q in P[:2000]])
    z = lambda v: (v - pm.mean(0)) / pm.std(0)
    zm = np.array([z(v).max() for v in pm])
    o = R[:, :, np.arange(5)[:, None], np.arange(NT), np.arange(NT)].mean((-1, -2))
    return name, dict(mean=(X.mean(0) + .5).tolist(), t=obs.tolist(), clusters=cl, max_mean=float(o.max()), max_at=[int(v) for v in np.unravel_index(z(o).argmax(), o.shape)], p_max_clips=float((1 + (zm >= z(o).max()).sum()) / 2001))


if __name__ == "__main__":
    dirs = ["WW"] if stage == "watch" else list(DIRS)
    out = dict(identity={}, others={}, position={}, info={}, classes={}, time={})
    for k in F[0]:
        if k.startswith("rank "):
            out["identity"][k[5:]] = identity([f[k] for f in F])
        elif k.startswith("score "):
            v = np.array([float(f[k]) for f in F])
            if "position" in k:
                out["position"][k[15:]] = dict(value=float(v.mean()), ci=interval(v), p=signflip(v - .5))
            else:
                out["info"][k[6:]] = dict(mean=float(v.mean()), min=float(v.min()), max=float(v.max()))
    for k in G[0]:
        if k.startswith("rank "):
            out["others"][k[5:]] = identity([g[k] for g in G])
        elif k.startswith("score position"):
            v = np.array([float(g[k]) for g in G])
            out["position"]["others " + k[15:]] = dict(value=float(v.mean()), ci=interval(v), p=signflip(v - .5))
    jobs = [(f"{d} {f}{m}", t) for d in dirs for f in "VP" for m in (("", " matched") if d in ("WW", "RR") else ("",)) for t in Y]
    with Pool(10) as p:
        for k, t, r in p.imap(class_job, jobs):
            out["classes"].setdefault(k, {})[t] = r
        for k, r in p.imap(clusters, [f"{d} {f}" for d in dirs for f in "VP"]):
            out["time"][k] = r
    if stage == "recall":
        I = out["identity"]
        for keys in (("WR V", "WR P"), [f"{d} {f}" for d in DIRS for f in "VP"]):
            tag = "holm_primary" if len(keys) == 2 else "holm_eight"
            for k, h in zip(keys, holm([I[k]["p"] for k in keys])):
                I[k][tag] = h
        for k, h in zip(("WR V", "WR P"), holm([out["others"][k]["p"] for k in ("WR V", "WR P")])):
            out["others"][k]["holm"] = h
        fam = [(f"WR {f}", t) for f in "VP" for t in ("20 classes", "4 classes", "human", "face", "fast")]
        for (k, t), h in zip(fam, holm([out["classes"][k][t]["p"] for k, t in fam])):
            out["classes"][k][t]["holm"] = h
        for f in "VP":
            x = np.array([[diag_mean(g[f"rank WR {f} recall second {q}"]) for q in (1, 2, 3)] for g in F])
            sl = (x[:, 2] - x[:, 0]) / 2
            out["info"][f"slope per second WR {f}"] = dict(mean=float(sl.mean()), ci=interval(sl), p_two_sided=float(2 * min(signflip(sl), signflip(-sl))))
    json.dump(out, open(RUN / f"summary_{stage}.json", "w"), indent=1)
    for g in ("identity", "others"):
        for k, r in out[g].items():
            print(f"{g} {k:42} {r['value']:.4f} [{r['ci'][0]:.4f}, {r['ci'][1]:.4f}] p {r['p']:.4f} (people {r['p_people']:.4f} clips {r['p_clips']:.4f}) >0.5: {r['above']:2} visible {r['smallest_visible']:.4f} neigh {r['neighbours']:.4f} p {r['neighbours_p']:.3f}", {q: round(r[q], 4) for q in r if q.startswith("holm")})
    for k, r in out["position"].items():
        print("position", k, round(r["value"], 4), np.round(r["ci"], 4), "p", round(r["p"], 4))
    for k, r in out["info"].items():
        print("info", k, r)
    for k, d in out["classes"].items():
        for t, r in d.items():
            print(f"class {k:12} {t:20} AUC {r['corrected']:.4f} [{r['ci'][0]:.4f}, {r['ci'][1]:.4f}] raw {r['value']:.4f} null {r['null']:.4f} p {r['p']:.4f} >0.5: {r['above']:2}", f"holm {r['holm']:.4f}" if "holm" in r else "")
    for k, r in out["time"].items():
        print("time", k, "max", round(r["max_mean"], 4), "at", r["max_at"], "p max clips", round(r["p_max_clips"], 4), r["clusters"][:3])
