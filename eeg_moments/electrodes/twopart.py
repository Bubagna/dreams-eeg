"""Amendment 1: ridge with one weight for the posterior region and one for all channels of a layout. Usage: twopart.py SUBJECT RUN_DIR N_PROCESSES [dry]"""
import multiprocessing as mp
import time

from elec import *

sub, out, procs, DRY = int(sys.argv[1]), Path(sys.argv[2]) / f"sub-{int(sys.argv[1]):02}", int(sys.argv[3]), sys.argv[4:] == ["dry"]
dst = out / ("twopart_dry.npz" if DRY else "twopart.npz")
assert not dst.exists(), "already run"
LAMBDA, REPEATS = [0, 0.1, 0.3, 1, 3], 1 if DRY else 5
REGION = set(LAYOUTS["posterior 32"]) | {NAMES.index(c) for c in ("Pz", "P9", "P10")}
TWO = ["full 127", "spread 64", "spread 32", "spread 16", "spread 8", "posterior 64"]
D, t0 = Data(sub), time.time()
Y = np.load(ROOT / "targets/semantic.npy").astype(float)[:N_TRAIN]
if DRY:
    Y = Y[np.random.default_rng(99).permutation(N_TRAIN)]


class Scored(Decoder):
    """Decoder that also returns the inner-fold score of the chosen alpha, so that lambda can be chosen with it."""

    def inner_averaged(self, A):
        v = np.zeros(len(ALPHAS))
        for i, j, m, B in self.parts:
            my, S, T = A[i].mean(0), m.v.T @ (A[i] - A[i].mean(0)), unit(A[j]).T
            for k, al in enumerate(ALPHAS):
                v[k] += diag_pct(unit((B / (m.w + al * m.scale)) @ S + my) @ T).mean() / len(self.parts)
        return v

    def inner_single(self, A):
        v = np.zeros(len(ALPHAS))
        for i, j, m, B, r, w in self.single:
            my, S, T = A[i].mean(0), m.v.T @ (A[i] - A[i].mean(0)), unit(A[j]).T
            for k, al in enumerate(ALPHAS):
                v[k] += (trial_pct(unit((B / (m.w + al * m.scale)) @ S + my) @ T, r) * w).sum() / len(self.single)
        return v


def task(a):
    w, n = a
    fold, f = folds(seed=100 + n // K), n % K
    tr, va = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
    e, Z, res = D.eyes(w, tr), project(Y, tr, va), {}
    for k in TWO:
        ch = LAYOUTS[k]
        reg = [c for c in ch if c in REGION]
        (Xr, xr), (Xa, xa) = (D.layout_features(w, tr, c, False, e) for c in (reg, ch))
        M = [Scored(np.c_[Xr / len(reg) ** 0.5, Xa * (l / len(ch)) ** 0.5], np.c_[xr / len(reg) ** 0.5, xa * (l / len(ch)) ** 0.5], D.trial_video, tr, va, fold[tr]) for l in LAMBDA]
        i, i1 = (np.unravel_index(np.argmax([getattr(m, g)(Z[tr]) for m in M]), (len(LAMBDA), len(ALPHAS))) for g in ("inner_averaged", "inner_single"))
        s = unit(M[i[0]].predict(Z[tr], ALPHAS[i[1]])) @ unit(Z[va]).T
        m = M[i1[0]]
        s1 = unit(m.b @ m.outer.coef(Z[tr], ALPHAS[i1[1]]) + m.outer.my) @ unit(Z[va]).T
        res[k] = diag_pct(s), trial_pct(s1, m.right), m.pick, (LAMBDA[i[0]], ALPHAS[i[1]], LAMBDA[i1[0]], ALPHAS[i1[1]]), s.astype(np.float32)
    return a, res


if __name__ == "__main__":
    avg, trial = (np.full((2, len(TWO), REPEATS, m), np.nan) for m in (N_TRAIN, len(D.trial_video)))
    chosen, score = np.zeros((2, len(TWO), REPEATS * K, 4)), np.zeros((2, len(TWO), REPEATS * K, 200, 200), np.float32)
    with mp.get_context("fork").Pool(procs) as pool:
        for (w, n), res in pool.imap_unordered(task, [(w, n) for n in range(REPEATS * K) for w in WINDOWS]):
            i, va = list(WINDOWS).index(w), np.flatnonzero(folds(seed=100 + n // K) == n % K)
            for j, k in enumerate(TWO):
                a, t, pick, c, s = res[k]
                avg[i, j, n // K, va], trial[i, j, n // K, pick], chosen[i, j, n], score[i, j, n] = a, t, c, s
            print(w, n, f"{time.time() - t0:.0f} s", flush=True)
    assert np.isfinite(avg).all() and np.isfinite(trial).all()
    np.savez(dst, layouts=np.array(TWO), avg=avg, trial=trial, chosen=chosen, score=score, trial_video=D.trial_video)
    if DRY:
        for i, w in enumerate(WINDOWS):
            print(w, {k: (round(float(avg[i, j].mean()), 3), round(float(trial[i, j].mean()), 3)) for j, k in enumerate(TWO)})
    print(f"done in {time.time() - t0:.0f} s")
