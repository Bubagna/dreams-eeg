"""Main cross-validation. Usage: run.py SUBJECT OUT_DIR [dry]   ("dry": pairs broken, one partition, few permutations: checks the code without showing a result)

Every score matrix (EEG of held-out video x candidate) is saved, all summaries are made from them by summarise.py.
"""
import json
import sys
import time
from pathlib import Path

from sem import *

sub, out, DRY = int(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:] == ["dry"]
assert not (out / "scores.npz").exists(), "already run"
out.mkdir(parents=True, exist_ok=True)
S, t0 = Subject(sub), time.time()
T = {n: np.load(ROOT / f"targets/{n}.npy").astype(np.float64)[:N_TRAIN] for n in ("semantic", "human", "frame", "mpnet")}
MOT, CAT = motion_features()[:N_TRAIN], categories()[0][:N_TRAIN].astype(float)
if DRY:
    p = np.random.default_rng(99).permutation(N_TRAIN)
    T, MOT, CAT = {n: v[p] for n, v in T.items()}, MOT[p], CAT[p]
REPEATS, N_PERM = (1, 5) if DRY else (5, 1000)
W = {"early": (0, 1.0), "sustained": (1.0, 2.9), "offset": (3.0, 3.5), "before": (-0.1, 0),
     "0-0.95": (0, 0.95), "1-1.95": (1.0, 1.95), "1.95-2.9": (1.95, 2.9),
     "0-0.5": (0, 0.5), "0.5-1": (0.5, 1.0), "1-1.5": (1.0, 1.5), "1.5-2": (1.5, 2.0), "2-2.5": (2.0, 2.5), "2.4-2.9": (2.4, 2.9), "3-3.5": (3.0, 3.5)}
FULL = ("early", "sustained", "offset", "before")
PIPES = {"raw": {}, "poly": dict(poly=True), "eyes": dict(eyes=True), "poly+eyes": dict(poly=True, eyes=True)}
scores, info, null = {}, {"alpha": {}, "r2": {}}, {}


def put(d, name, f, value):
    d.setdefault(name, [None] * (REPEATS * K))[f] = value


def null_run(name, M, tr, va, fold, A, C, cat):
    """Same permutations for every fold, so that the mean over folds is one draw of the null. A, C: projected targets, or labels."""
    rng, v = np.random.default_rng(1000), np.zeros(N_PERM)
    full = np.full((N_TRAIN, A.shape[1]), np.nan)
    full[tr], full[va] = A, C
    for i in range(N_PERM):
        q = full[restricted_permutation(fold, rng)]
        v[i] = np.nanmean(auc(M.labels(q[tr], None)[0], q[va] > 0.5)) if cat else diag_pct(M.retrieval(q[tr], q[va])[0]).mean()
    null[name] = null.get(name, 0) + v / K


for r in range(REPEATS):
    fold = folds(seed=100 + r)
    for f in range(K):
        n, tr, va = r * K + f, np.flatnonzero(fold != f), np.flatnonzero(fold == f)
        assert not set(tr) & set(va) and len(tr) == 800
        inner = fold[tr]
        # targets of this division
        motion, frame = Model(MOT, tr, va, inner), Model(T["frame"], tr, va, inner)
        Y = {k: project(v, tr, va) for k, v in T.items()}
        Y["motion"] = project(MOT, tr, va)
        for k in ("semantic", "human", "mpnet"):
            R, r2, al = remove(motion, T[k])
            Y[k + " - motion"] = project(R, tr, va)
            put(info["r2"], f"motion -> {k}", n, r2), put(info["alpha"], f"motion -> {k}", n, al)
        R, r2, _ = remove(frame, T["human"])
        Y["human - frame"] = project(R, tr, va)
        put(info["r2"], "frame -> human", n, r2)

        def run(name, X, which, cats=True):
            M = Model(X, tr, va, inner)
            for k in which:
                s, al = M.retrieval(Y[k][tr], Y[k][va])
                put(scores, f"{name} | {k}", n, s.astype(np.float32)), put(info["alpha"], f"{name} | {k}", n, al)
            if cats:
                p, al = M.labels(CAT[tr], None)
                put(scores, f"{name} | categories", n, p.astype(np.float32)), put(info["alpha"], f"{name} | categories", n, al)
            return M

        run("motion energy", MOT, ("semantic", "human", "mpnet"))
        for w, (a, b) in W.items():
            for p, o in PIPES.items():
                if (w == "before" and "poly" in p) or (w not in FULL and p in ("raw", "poly") and w != "0-0.95"):
                    continue
                X = S.features(a, b, tr, **o)[:N_TRAIN]
                M = run(f"{w} {p}", X, tuple(Y) if w in FULL else ("semantic", "semantic - motion"))
                if r == 0:
                    if (w, p) == ("early", "raw"):
                        null_run("A", M, tr, va, fold, Y["semantic - motion"][tr], Y["semantic - motion"][va], False)
                    if (w, p) == ("sustained", "poly+eyes"):
                        null_run("B1", M, tr, va, fold, Y["semantic"][tr], Y["semantic"][va], False)
                        null_run("B2", M, tr, va, fold, CAT[tr], CAT[va], True)
                if w in ("early", "sustained") and p in ("raw", "poly+eyes"):  # exploratory: motion removed from the EEG as well
                    R = remove(motion, X)
                    run(f"{w} {p}, EEG - motion", R[0], ("semantic", "semantic - motion"))
                    put(info["r2"], f"motion -> EEG {w} {p}", n, R[1])
            if w in FULL:
                run(f"{w} eyes only", S.eye_features(a, b, tr)[:N_TRAIN], ("semantic", "semantic - motion", "motion"))
        # simulated leak of the high-pass: the first second of video q[v], as it would reach the late signal, added to the trials of video v
        q = restricted_permutation(fold, np.random.default_rng(500 + r))
        if f == 0:
            ev = np.zeros((N_TRAIN, 127, 360))
            for v in range(N_TRAIN):
                ev[v] = np.nan_to_num(S.eeg[np.flatnonzero(S.row == v)]).mean(0)
            taper = np.zeros(360)
            taper[10:110] = 1
            taper[100:110] = 0.5 + 0.5 * np.cos(np.pi * np.arange(10) / 10)
            leak = high_pass_leak(ev * taper)
            info.setdefault("leak_uV", dict(evoked_sd=float(ev[:, :, 10:110].std() * 1e6), leak_sd_1_3s=float(leak[:, :, 110:300].std() * 1e6), after_parabola=float(detrend(leak[:, :, 110:300]).std() * 1e6)))
        extra = np.zeros((len(S.row), 127, 360), np.float32)
        i = S.row < N_TRAIN
        for gain in (1, 5):
            extra[i] = gain * leak[q[S.row[i]]]
            for p in ("raw", "poly"):
                X = S.features(1.0, 2.9, tr, extra=extra, **PIPES[p])[:N_TRAIN]
                M = Model(X, tr, va, inner)
                s, _ = M.retrieval(Y["semantic"][q[tr]], Y["semantic"][q[va]])
                put(scores, f"leak x{gain} {p} | semantic", n, s.astype(np.float32))
        print(f"partition {r} fold {f} done, {time.time() - t0:.0f} s", flush=True)

folds_all = np.array([folds(seed=100 + r) for r in range(REPEATS)])
np.savez(out / "scores.npz", **{k: np.stack(v) for k, v in scores.items()})
np.savez(out / "null.npz", folds=folds_all, categories=CAT, **null)
json.dump(info, open(out / "info.json", "w"), indent=1)
if DRY:
    for k, v in scores.items():
        print(f"{k:50s}", np.round(np.mean([diag_pct(s) if s.shape[0] == s.shape[1] else np.nanmean(auc(s, CAT[folds_all[i // K] == i % K] > 0.5)) for i, s in enumerate(v)]), 3))
print({k: (round(float(v.mean()), 4), round(float(v.std()), 4)) for k, v in null.items()}, info.get("leak_uV"))
print(f"done in {time.time() - t0:.0f} s")
