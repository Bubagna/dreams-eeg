"""Simulation of a pure tail (protocol, secondary 1; amendment 3). Usage: tail_rep.py SUBJECT RUN_DIR/sub-0X [grid2]   (after run_rep.py; grid2: early gain at most 2, amendment 5)

The size of the early signal is set so that the simulated first second is decoded as well as the real one, then the size of the late one so that the simulated late rank equals the observed one.
"""
import time

from rep import *

sub, out = int(sys.argv[1]), Path(sys.argv[2])
LOW = sys.argv[3:] == ["grid2"]
NAME = "tail_grid2" if LOW else "tail"
assert not (out / f"{NAME}.json").exists(), "already run"
S, t0 = Subject(sub), time.time()
Y, s = np.load(ROOT / "targets/semantic.npy").astype(float)[:N_TRAIN], np.load(out / "scores.npz")
observed = {k: float(np.mean([diag_pct(a[np.ix_(i, i)].astype(float)).mean() for a in s[k] for i in [np.isfinite(np.diag(a))]])) for k in ("primary", "first second", "beyond the tail")}
T, GRID = Tail(S), {}


def simulate(early, late, seed, parts):
    """Rank of every video for one draw of the noise; partition seed % 5."""
    Z, fold, v = T.subject(early, late, seed), folds(seed=100 + seed % 5), {p: np.full(N_TRAIN, np.nan) for p in parts}
    ok = valid_videos(Z)
    for f in range(K):
        tr, va = np.flatnonzero((fold != f) & ok), np.flatnonzero((fold == f) & ok)
        A = project(Y, tr, va)
        fit = lambda X: Model(X[:N_TRAIN], tr, va, fold[tr])
        score = lambda M: diag_pct(M.retrieval(A[tr], A[va])[0])
        if "late" in parts:
            X = Z.features(*LATE, tr, eyes=True)[:N_TRAIN]
            v["late"][va] = score(fit(X))
        if "first second" in parts:
            M = fit(Z.features(0, 1.0, tr, eyes=True))
            v["first second"][va] = score(M)
        if "beyond the tail" in parts:
            v["beyond the tail"][va] = score(fit(remove(M, X)[0]))
    return v


def match(part, goal, call, grid):
    got = [float(np.mean([np.nanmean(call(g, seed)[part]) for seed in range(4)])) for g in grid]
    GRID[part] = dict(goal=goal, grid=grid, rank=got)
    print(part, GRID[part], f"{time.time() - t0:.0f} s", flush=True)
    g, r = [0.0, *grid], [0.5, *got]
    k = next((k for k in range(1, len(g)) if r[k] >= goal), None)
    return g[-1] if k is None else 0.0 if goal <= 0.5 else g[k - 1] + (g[k] - g[k - 1]) * (goal - r[k - 1]) / (r[k] - r[k - 1])


ge = match("first second", observed["first second"], lambda g, seed: simulate(g, 0, seed, ("first second",)), [0.7, 1.0, 1.4, 2.0] if LOW else [1.0, 2.0, 3.0, 4.5, 7.0])
gl = match("late", observed["primary"], lambda g, seed: simulate(ge, g, seed, ("late",)), [1.0, 2.0, 3.0, 4.5, 7.0])
V = [simulate(ge, gl, 100 + j, ("late", "first second", "beyond the tail")) for j in range(10)]
np.savez(out / f"{NAME}.npz", **{p: np.array([v[p] for v in V]) for p in V[0]})
res = dict(observed=observed, simulated={p: float(np.nanmean([v[p] for v in V])) for p in V[0]}, sd_over_draws={p: float(np.std([np.nanmean(v[p]) for v in V])) for p in V[0]}, gain_early=ge, gain_late=gl, search=GRID,
           reliability=T.reliability.tolist())
json.dump(res, open(out / f"{NAME}.json", "w"), indent=1)
print({k: v for k, v in res.items() if k not in ("reliability", "search")}, f"{time.time() - t0:.0f} s")
