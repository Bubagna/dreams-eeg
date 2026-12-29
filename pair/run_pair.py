"""Stages of the PAIR transfer analysis. Usage: run_pair.py features | leak | broken | synthetic | watch | recall"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pair import *  # noqa: E402,F403

FEAT = RUN / "features"
POST = [i for i, c in enumerate(CH) if c[0] in "PO" or c.startswith("CB")]
FRONT = [CH.index(c) for c in OCULAR]


def build(a):
    s, r = a
    f = features(*load_raw(s, r))
    np.savez(FEAT / f"{s:02}_{r}.npz", **f)
    return s, r, [CH[i] for i in np.flatnonzero(~f["good"])]


def raws(s):
    return [dict(np.load(FEAT / f"{s:02}_{r}.npz")) for r in (1, 2, 3)]


def shuffle(raw, rng):
    """Break the link between trials and clips: one permutation inside blocks, watch and recall of a trial stay together."""
    p = np.concatenate([b * 50 + rng.permutation(50) for b in range(5)])
    return {k: (v if k == "good" else v[p]) for k, v in raw.items()}


def analyse(recs, dirs, extra=True, variants=None):
    """All rows for one participant. recs: three prepared recordings. Returns scores (dict), rank matrices (dict), pooled similarity (dict)."""
    sc, R, SS, T = {}, {}, {}, {}

    def put(name, S):
        r = ranks(S)
        R[name] = R.get(name, 0) + r / 3
        return r

    for t in range(3):
        A, B, C = recs[(t + 1) % 3], recs[(t + 2) % 3], recs[t]
        for fam in "VP":
            W, tm = fit(A, B, fam)
            te = {c: unit(C[fam + c] @ W) for c in "wr"}
            for d in dirs:
                a, b = DIRS[d]
                S = pooled(tm[a], te[b])
                put(f"{d} {fam}", S)
                SS[f"{d} {fam} {t}"] = S.astype(np.float32)
                sc[f"position {d} {fam}"] = sc.get(f"position {d} {fam}", 0) + position_rank(S) / 3
                if a == b:
                    M = matched(tm[a], te[b])
                    put(f"{d} {fam} matched", M)
                    SS[f"{d} {fam} matched {t}"] = M.astype(np.float32)
                if extra:
                    T[f"{d} {fam}"] = T.get(f"{d} {fam}", 0) + time_matrix(tm[a], te[b]) / 3
            if extra and "WR" in dirs:
                n, m = te["r"].shape[1], tm["w"].shape[1]
                for q in range(3):
                    put(f"WR {fam} recall second {q + 1}", pooled(tm["w"], te["r"], te=slice(q * n // 3, (q + 1) * n // 3)))
                    put(f"RR {fam} recall second {q + 1}", pooled(tm["r"], te["r"], te=slice(q * n // 3, (q + 1) * n // 3)))
                put(f"WR {fam} watch 0-1 s", pooled(tm["w"][:, :m // 2], te["r"]))
                put(f"WR {fam} watch 1-2 s", pooled(tm["w"][:, m // 2:], te["r"]))
                D, info = remove_trace(A, B, C, fam)
                for k, v in info.items():
                    sc[f"trace {k} {fam}"] = sc.get(f"trace {k} {fam}", 0) + v / 3
                u = unit(D[fam + "r"] @ W)
                put(f"WR {fam} trace removed", pooled(tm["w"], u))
                put(f"RR {fam} trace removed", pooled(tm["r"], u))
                put(f"WR {fam} trace removed, last second", pooled(tm["w"], u, te=slice(2 * n // 3, n)))
    for name, v in (variants or {}).items():
        r, s2, _, _ = analyse(v, dirs, extra=False)[1], None, None, None
        for k, x in r.items():
            R[f"{k} | {name}"] = x
    return sc, R, SS, T


def save(s, res, out):
    sc, R, SS, T = res
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / f"{s:02}.npz", **{"score " + k: v for k, v in sc.items()}, **{"rank " + k: v for k, v in R.items()}, **{"sim " + k: v for k, v in SS.items()}, **{"time " + k: v for k, v in T.items()})


def variants(raw):
    return {"ocular only": [prepare(r, channels=FRONT) for r in raw], "ocular removed": [prepare(r, regress=True) for r in raw], "posterior": [prepare(r, channels=POST) for r in raw]}


def broken(s):
    rng = np.random.default_rng(1000 + s)
    raw = [shuffle(r, rng) for r in raws(s)]
    save(s, analyse([prepare(r) for r in raw], DIRS, variants=variants(raw)), RUN / "broken")


def true(a):
    s, stage = a
    raw = raws(s)
    dirs = ["WW"] if stage == "watch" else list(DIRS)
    save(s, analyse([prepare(r) for r in raw], dirs, variants=variants(raw)), RUN / stage)


def leak(s):
    rng = np.random.default_rng(s)
    recs = [prepare(r) for r in raws(s)]
    for fam in "VP":
        W, tm = fit(recs[0], recs[1], fam)
        noise = {k: rng.standard_normal(v.shape).astype(np.float32) for k, v in recs[2].items()}
        recs2 = [prepare(r) for r in raws(s)[:2]] + [noise]
        W2, tm2 = fit(recs2[0], recs2[1], fam)
        assert (W == W2).all() and all((tm[c] == tm2[c]).all() for c in "wr")
    return True


def synthetic(a):
    """kind, size: SD of the added signal at its peak relative to the median channel SD of the epoch"""
    s, kind, size = a
    rng, com = np.random.default_rng(5000 + s), np.random.default_rng(77)
    n = 62
    top = com.standard_normal((250, n)) @ np.linalg.qr(com.standard_normal((n, n)))[0]
    top -= top.mean(1, keepdims=True)
    z = com.standard_normal((250, n))
    drift = z - detrend(z)  # position-locked, only slow components
    recs = []
    for r in (1, 2, 3):
        w, x = load_raw(s, r)
        p = np.concatenate([b * 50 + rng.permutation(50) for b in range(5)])
        w, x = w[p].copy(), x[p].copy()
        sd = np.median(w.std(-1))
        tw, tr = np.arange(400) / FS, np.arange(600) / FS
        if kind == "drift":
            g = size * sd * drift / drift.std()
            w += g[:, :, None]
            x += g[:, :, None]
        else:
            bump = lambda t, a, b: np.where((t > a) & (t < b), np.sin(np.pi * (t - a) / (b - a)) ** 2, 0)
            on = rng.uniform(0, 2.5, 250)
            ew, er = bump(tw, 0.2, 0.8)[None].repeat(250, 0), np.array([bump(tr, o, o + 0.5) for o in on])
            if kind == "alpha":
                q = np.abs(top)
                ew = ew * np.sin(2 * np.pi * (10 * tw + rng.random((250, 1))))
                er = er * np.sin(2 * np.pi * (10 * tr + rng.random((250, 1))))
            else:
                q = top
            w += size * sd * q[:, :, None] * ew[:, None]
            x += size * sd * q[:, :, None] * er[:, None]
        recs.append(prepare(features(w, x)))
    res = analyse(recs, DIRS, extra=False)
    out = {k: float(diag_mean(v)) for k, v in res[1].items()}
    out |= {k: v for k, v in res[0].items()}
    out |= {k + " neighbours": float((diag_mean(v, 1) + diag_mean(v, -1)) / 2) for k, v in res[1].items()}
    return kind, size, s, out


def broken_many(a):
    s, seed = a
    rng = np.random.default_rng(100000 + 1000 * seed + s)
    r = analyse([prepare(shuffle(q, rng)) for q in raws(s)], DIRS, extra=False)[1]
    return seed, s, {k: float(diag_mean(v)) for k, v in r.items()}


def group_templates(stage, dirs):
    """Templates from the other 19 people (all recordings). Test: every recording of the left-out person."""
    M, V = {}, {}
    for s in SUBS:
        recs = [prepare(r) for r in raws(s)]
        for k in ("Vw", "Vr", "Pw", "Pr"):
            M[s, k] = sum(r[k] for r in recs) / 3
        for fam in "VP":
            q = np.concatenate([(recs[i][fam + c] - recs[j][fam + c]).reshape(-1, recs[0][fam + "w"].shape[-1]) for c in "wr" for i, j in ((0, 1), (1, 2))]).astype(np.float64) / np.sqrt(2)
            V[s, fam] = q.T @ q / len(q)
        print("mean", s, flush=True)
    for s in SUBS:
        R, sc, recs, bl = {}, {}, [prepare(r) for r in raws(s)], {}
        o = [q for q in SUBS if q != s]
        for fam in "VP":
            C = sum(V[q, fam] for q in o) / 19
            C = 0.9 * C + 0.1 * np.trace(C) / len(C) * np.eye(len(C))
            e, v = np.linalg.eigh(C)
            W = (v / np.sqrt(e)) @ v.T
            for d in dirs:
                a, b = DIRS[d]
                tm = unit(sum(M[q, fam + a] for q in o) / 19 @ W)
                for t in range(3):
                    te = unit(recs[t][fam + b] @ W)
                    S = pooled(tm, te)
                    R[f"{d} {fam}"] = R.get(f"{d} {fam}", 0) + ranks(S) / 3
                    sc[f"position {d} {fam}"] = sc.get(f"position {d} {fam}", 0) + position_rank(S) / 3
                    if a == b:
                        m = matched(tm, te)
                        R[f"{d} {fam} matched"] = R.get(f"{d} {fam} matched", 0) + ranks(m) / 3
                        sc[f"rank per recording {d} {fam} {t}"] = diag_mean(ranks(m))
                        # block of the recording (row) against template block (column), same trial number
                        sc[f"blocks {d} {fam} {t}"] = np.array([[np.diagonal(m[i * 50:i * 50 + 50, j * 50:j * 50 + 50]).mean() for j in range(5)] for i in range(5)])
        save(s, (sc, R, {}, {}), RUN / f"{stage}_others")


if __name__ == "__main__":
    stage, n = sys.argv[1], 10
    RUN.mkdir(parents=True, exist_ok=True)
    if stage == "features":
        FEAT.mkdir(exist_ok=True)
        with Pool(n) as p:
            for s, r, bad in p.imap(build, [(s, r) for s in SUBS for r in (1, 2, 3)]):
                print(s, r, "zeroed channels:", bad, flush=True)
    elif stage == "leak":
        with Pool(n) as p:
            print("leak check passed", all(p.map(leak, SUBS)))
    elif stage == "broken_many":
        with Pool(n) as p:
            json.dump(p.map(broken_many, [(s, q) for q in range(40) for s in SUBS], chunksize=4), open(RUN / "broken_many.json", "w"))
    elif stage == "drift":
        with Pool(n) as p:
            json.dump(p.map(synthetic, [(s, "drift", z) for z in (1.0, 3.0) for s in SUBS], chunksize=1), open(RUN / "synthetic_drift.json", "w"))
    elif stage == "synthetic":
        jobs = [(s, k, z) for k, zs in (("voltage", (0.05, 0.1, 0.2, 0.4)), ("alpha", (0.1, 0.2, 0.4, 0.8)), ("drift", (1.0, 3.0))) for z in zs for s in SUBS]
        with Pool(n) as p:
            res = p.map(synthetic, jobs, chunksize=1)
        json.dump(res, open(RUN / "synthetic.json", "w"))
    elif stage == "broken":
        with Pool(5) as p:
            p.map(broken, SUBS, chunksize=1)
    else:
        assert stage in ("watch", "recall") and not (RUN / stage).exists(), "already run"
        if stage == "recall":
            assert (RUN / "OPEN_RECALL").exists(), "watch stage not signed off"
        with Pool(5) as p:
            p.map(true, [(s, stage) for s in SUBS], chunksize=1)
        group_templates(stage, ["WW"] if stage == "watch" else list(DIRS))
    print("done", stage)
