"""All layouts of one subject. Usage: run_elec.py SUBJECT OUT_DIR N_PROCESSES [dry]   (dry: shuffled targets, one partition, 5 random subsets, 20 permutations)

Saved: percentile rank of every video (averaged) and of every trial (single viewing) for every layout, window, partition; score matrices of the fixed layouts; permutation nulls. No result is printed for true pairs.
"""
import multiprocessing as mp
import time

from elec import *

sub, out, procs, DRY = int(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), sys.argv[4:] == ["dry"]
assert not (out / "ranks.npz").exists(), "already run"
out.mkdir(parents=True, exist_ok=True)
REPEATS, N_PERM = (1, 20) if DRY else (5, 200)
FIXED = [(k, ref) for ref in ("Fz", "average") for k in LAYOUTS]
CONF = FIXED + [(k, "Fz") for k in RANDOM if not DRY or int(k.split("#")[1]) < 5]
BROKEN = [("full 127", "Fz"), ("spread 8", "Fz"), ("posterior 8", "Fz"), ("spread 64", "Fz"), ("posterior 64", "Fz")]
D, t0 = Data(sub), time.time()
Y = np.load(ROOT / "targets/semantic.npy").astype(float)[:N_TRAIN]
if DRY:
    Y = Y[np.random.default_rng(99).permutation(N_TRAIN)]
ALL, SETS = np.ones(N_TRAIN, bool), LAYOUTS | RANDOM


def task(a):
    w, n = a
    fold, f = folds(seed=100 + n // K), n % K
    tr, va = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
    e, Z, res = D.eyes(w, tr), project(Y, tr, va), {}
    for c in CONF:
        M = Decoder(*D.layout_features(w, tr, SETS[c[0]], c[1] == "average", e), D.trial_video, tr, va, fold[tr])
        s, al = M.retrieval(Z[tr], Z[va])
        s1, al1 = M.one_viewing(Z[tr], Z[va])
        r = dict(avg=diag_pct(s), trial=trial_pct(s1, M.right), pick=M.pick, alpha=(al, al1))
        if c in FIXED:
            r["score"] = s.astype(np.float32)
            if n < K and c[1] == "Fz":
                r["score1"] = s1.astype(np.float32)
        if n < K and c in BROKEN:
            rng, null, wt = np.random.default_rng(1000), np.zeros((N_PERM, 2)), 1 / np.bincount(M.right)[M.right] / len(va)
            for i in range(N_PERM):
                q = permutation(fold, rng, ALL)
                null[i] = diag_pct(M.retrieval(Z[q[tr]], Z[q[va]])[0]).mean(), (trial_pct(M.one_viewing(Z[q[tr]], Z[q[va]])[0], M.right) * wt).sum()
            r["null"] = null
        res[c] = r
    return a, res


if __name__ == "__main__":
    tasks = [(w, n) for n in range(REPEATS * K) for w in WINDOWS]
    lab = [" | ".join(c) for c in CONF]
    avg, trial = (np.full((2, len(CONF), REPEATS, m), np.nan) for m in (N_TRAIN, len(D.trial_video)))
    alpha, null = np.zeros((2, len(CONF), REPEATS * K, 2)), np.zeros((2, len(BROKEN), N_PERM, 2))
    score, score1 = np.full((2, len(FIXED), REPEATS * K, 200, 200), np.nan, np.float32), np.full((2, len(LAYOUTS), len(D.trial_video), 200), np.nan, np.float32)
    F = np.array([folds(seed=100 + r) for r in range(REPEATS)])
    with mp.get_context("fork").Pool(procs) as pool:
        for (w, n), res in pool.imap_unordered(task, tasks):
            i, r, va = list(WINDOWS).index(w), n // K, np.flatnonzero(F[n // K] == n % K)
            for c, v in res.items():
                j = CONF.index(c)
                avg[i, j, r, va], trial[i, j, r, v["pick"]], alpha[i, j, n] = v["avg"], v["trial"], v["alpha"]
                if "score" in v:
                    score[i, j, n] = v["score"]
                if "score1" in v:
                    score1[i, j, v["pick"]] = v["score1"]
                if "null" in v:
                    null[i, BROKEN.index(c)] += v["null"] / K
            print(w, n, f"{time.time() - t0:.0f} s", flush=True)
    assert np.isfinite(avg).all() and np.isfinite(trial).all()
    np.savez(out / "ranks.npz", conf=np.array(lab), windows=np.array(list(WINDOWS)), folds=F, trial_video=D.trial_video, avg=avg, trial=trial, alpha=alpha, null=null, broken=np.array([" | ".join(c) for c in BROKEN]))
    np.savez(out / "scores.npz", score=score, score1=score1)
    json.dump(dict(names=NAMES, sets=SETS), open(out / "layouts.json", "w"))
    if DRY:
        for i, w in enumerate(WINDOWS):
            for j, c in enumerate(lab):
                print(f"{w:6s} {c:26s} averaged {avg[i, j].mean():.3f}  single {np.mean([trial[i, j, 0, D.trial_video == v].mean() for v in range(N_TRAIN)]):.3f}")
            print(w, "null means", dict(zip((" | ".join(c) for c in BROKEN), null[i].mean(1).round(3).tolist())))
    print(f"done in {time.time() - t0:.0f} s")
