"""Exploratory additions after the results were seen (power family only). Usage: explore.py trace | parts"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pair  # noqa: E402
from pair import *  # noqa: E402,F403
from run_pair import raws, shuffle  # noqa: E402

GRID = (0.0, 0.05, 0.1, 0.15, 0.2, 0.3)
TEMPORAL = ("FT7", "FT8", "T7", "T8", "TP7", "TP8", "F7", "F8", "P7", "P8", "CB1", "CB2")
CENTRAL = tuple(c for c in CH if c[:2] in ("FC", "CP") or (c[0] == "C" and c[1] in "123456Z"))
CENTRAL = tuple(c for c in CENTRAL if c[-1] not in "78")
POSTERIOR = tuple(c for c in CH if c[0] in "PO" and c not in TEMPORAL)
FRONTAL = tuple(c for c in CH if c[0] == "F" and c not in TEMPORAL and c not in CENTRAL)


def score(recs, extra=False, dirs=("WR", "RR")):
    out = {}

    def add(k, S):
        out[k] = out.get(k, 0) + ranks(S) / 3
    for t in range(3):
        A, B, C = recs[(t + 1) % 3], recs[(t + 2) % 3], recs[t]
        W, tm = fit(A, B, "P")
        te = {c: unit(C["P" + c] @ W) for c in "wr"}
        for d in dirs:
            add(d, pooled(tm[DIRS[d][0]], te[DIRS[d][1]]))
        if extra:
            for q in range(3):
                add(f"WR second {q + 1}", pooled(tm["w"], te["r"], te=slice(2 * q, 2 * q + 2)))
            D, info = remove_trace(A, B, C, "P")
            u = unit(D["Pr"] @ W)
            add("WR trace removed", pooled(tm["w"], u))
            out["r2"] = out.get("r2", 0) + info["r2_test"] / 3
    return {k: (float(v) if k == "r2" else v) for k, v in out.items()}


def trace(a):
    s, seed, shape, g = a
    rng = np.random.default_rng(9000 + 100 * seed + s)
    recs = []
    for r in raws(s):
        q, z = prepare(r), prepare(shuffle(r, rng))
        w = np.ones(6) if shape == "constant" else np.exp(-(np.arange(6) * 0.5 + 0.25) / 2) / np.exp(-(np.arange(6) * 0.5 + 0.25) / 2).mean()
        recs.append(dict(Vw=q["Vw"], Pw=q["Pw"], Vr=z["Vr"], Pr=(z["Pr"] + g * q["Pw"].mean(1)[:, None] * w[None, :, None]).astype(np.float32)))
    return s, seed, shape, g, {k: (v if k == "r2" else float(diag_mean(v))) for k, v in score(recs, True).items()}


def parts(s):
    raw, out = raws(s), {}
    base = [prepare(r) for r in raw]
    idx = lambda names: np.array([CH.index(c) for c in names])
    sel = {f"band {lo}-{hi} Hz": np.arange(62) + 62 * i for i, (lo, hi) in enumerate(BANDS)}
    for n, c in (("frontal", FRONTAL), ("central", CENTRAL), ("temporal edge", TEMPORAL), ("posterior midline", POSTERIOR)):
        sel["region " + n] = np.concatenate([idx(c) + 62 * i for i in range(3)])
    sel["without temporal edge"] = np.concatenate([np.setdiff1d(np.arange(62), idx(TEMPORAL)) + 62 * i for i in range(3)])
    for k, i in sel.items():
        r = score([{**b, "Pw": b["Pw"][..., i], "Pr": b["Pr"][..., i]} for b in base], dirs=("WW", "RR", "WR"))
        out |= {f"{k} | {d}": v for d, v in r.items()}
    old = pair.detrend
    for n in (4, 16):
        pair.detrend = lambda y, order=n: old(y, order)
        out |= {f"trend {n} components | {d}": v for d, v in score([prepare(r) for r in raw], dirs=("WW", "RR", "WR")).items()}
    pair.detrend = old
    return out


if __name__ == "__main__":
    with Pool(10) as p:
        if sys.argv[1] == "trace":
            res = p.map(trace, [(s, q, sh, g) for sh in ("constant", "decaying") for g in GRID for q in range(5) for s in SUBS], chunksize=2)
            json.dump(res, open(RUN / "explore_trace.json", "w"))
            for sh in ("constant", "decaying"):
                for g in GRID:
                    o = [r[4] for r in res if r[2] == sh and r[3] == g]
                    print(sh, g, {k: round(float(np.mean([q[k] for q in o])), 4) for k in o[0]})
        else:
            res, P, out = p.map(parts, SUBS), local_perms(10000), {}
            print({"frontal": FRONTAL, "central": CENTRAL, "temporal": TEMPORAL, "posterior": POSTERIOR})
            for k in res[0]:
                x = np.array([diag_mean(r[k]) for r in res])
                nul = clip_perm_null(np.mean([r[k] for r in res], 0), P)
                pv = max(signflip(x - .5), float((1 + (nul >= x.mean()).sum()) / 10001))
                out[k] = dict(value=float(x.mean()), ci=interval(x), p=pv, people=x.tolist())
                print(f"{k:40} {x.mean():.4f} {np.round(interval(x), 4)} p {pv:.4f}")
            json.dump(out, open(RUN / "explore_parts.json", "w"), indent=1)
