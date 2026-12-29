"""Exploratory parts and description of the signal. Usage: explore.py SUBJECT OUT_DIR"""
import json
import sys
import time
from pathlib import Path

from sem import *

sub, out = int(sys.argv[1]), Path(sys.argv[2])
assert not (out / "explore.json").exists()
S, t0, res, arr = Subject(sub), time.time(), {}, {}
Y, CAT = np.load(ROOT / "targets/semantic.npy").astype(float)[:N_TRAIN], categories()[0][:N_TRAIN].astype(float)
tr_trials = S.row < N_TRAIN

# mean response, to see when the response to the end of the video starts
m = np.nan_to_num(np.mean([np.nan_to_num(S.eeg[np.flatnonzero(S.ses == s)][tr_trials[S.ses == s]]).mean(0) for s in range(1, 9)], 0))
arr["mean response"] = (m - m.mean(0)).astype(np.float32)
arr["gfp"] = arr["mean response"].std(0) * 1e6

# identity of the training videos between their two sessions, 250 candidates of the same quarter, no target
allv = np.arange(N_TRAIN)
for w, (a, b) in {"early": (0, 1.0), "sustained": (1.0, 2.9), "offset": (3.0, 3.5), "before": (-0.1, 0)}.items():
    for name, o in {"raw": {}, "poly+eyes": dict(poly=True, eyes=True)}.items():
        if w == "before" and o:
            continue
        row, P = S.row.copy(), np.zeros(N_TRAIN)
        half = np.zeros(len(row), int)
        for q in range(4):  # the two sessions of each quarter
            u = np.unique(S.ses[(row >= q * 250) & (row < (q + 1) * 250)])
            assert len(u) == 2, u
            half[(S.ses == u[1]) & (row < N_TRAIN)] = 1
        X = []
        for h in (0, 1):  # hide the other half by moving it to rows that are ignored
            S.row = np.where((half == h) & (row < N_TRAIN), row, 1101)
            present = np.unique(S.row[(S.row < N_TRAIN) & (S.has_eye if o else True)])
            feats = S.features(a, b, present, **o)
            X.append((feats[:N_TRAIN], present))
            S.row = row
        both = np.intersect1d(X[0][1], X[1][1])
        v = np.full(N_TRAIN, np.nan)
        for q in range(4):
            i = both[both // 250 == q]
            A, B = (unit(x[i] - x[i].mean(0)) for x, _ in X)
            v[i] = (diag_pct(A @ B.T) + diag_pct(B @ A.T)) / 2
        arr[f"identity {w} {name}"] = v
        print(f"identity {w} {name}: {np.nanmean(v):.3f}, {time.time() - t0:.0f} s", flush=True)

# sliding windows of 250 ms, two partitions, with and without eye signals, and eyes only
starts = np.round(np.arange(0, 3.26, 0.1), 2)
arr["sliding starts"] = starts
for name in ("raw", "eyes", "eyes only", "sem - motion"):
    arr[f"sliding {name}"] = np.zeros((len(starts), 2, N_TRAIN))
MOT = motion_features()[:N_TRAIN]
for r in range(2):
    fold = folds(seed=100 + r)
    for f in range(K):
        tr, va = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
        Z = project(Y, tr, va)
        Zm = project(remove(Model(MOT, tr, va, fold[tr]), Y)[0], tr, va)
        for i, a in enumerate(starts):
            b = round(a + 0.25, 2)
            M = Model(S.features(a, b, tr)[:N_TRAIN], tr, va, fold[tr])
            arr["sliding raw"][i, r, va] = diag_pct(M.retrieval(Z[tr], Z[va])[0])
            arr["sliding sem - motion"][i, r, va] = diag_pct(M.retrieval(Zm[tr], Zm[va])[0])
            M = Model(S.features(a, b, tr, eyes=True)[:N_TRAIN], tr, va, fold[tr])
            arr["sliding eyes"][i, r, va] = diag_pct(M.retrieval(Z[tr], Z[va])[0])
            M = Model(S.eye_features(a, b, tr)[:N_TRAIN], tr, va, fold[tr])
            arr["sliding eyes only"][i, r, va] = diag_pct(M.retrieval(Z[tr], Z[va])[0])
        print(f"sliding, partition {r} fold {f}, {time.time() - t0:.0f} s", flush=True)

# train at one time, test at another: bins of 100 ms, one whitening for the whole trial (so not self-contained), one partition
fold, nb = folds(seed=100), 35
G = np.zeros((nb, nb, N_TRAIN), np.float32)
for f in range(K):
    tr, va = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
    Z, X = project(Y, tr, va), S.features(0, 3.5, tr)[:N_TRAIN].reshape(N_TRAIN, 127, 35, 2).mean(-1)
    X = X / X[tr].std(0)
    for i in range(nb):
        M = Model(X[:, :, i], tr, va, fold[tr])
        al = M.choose(Z[tr], lambda p, j: diag_pct(unit(p) @ unit(Z[tr][j]).T).mean())
        W = M.outer.coef(Z[tr], al)
        for k in range(nb):
            G[i, k, va] = diag_pct(unit(M.outer.basis(X[va][:, :, k]) @ W + M.outer.my) @ unit(Z[va]).T)
arr["generalisation"] = G.mean(-1)
print("generalisation done", f"{time.time() - t0:.0f} s", flush=True)

# silent videos: trained on the 968 videos with sound, 32 silent candidates; reference: 100 draws of 32 videos with sound
SILENT = np.array([int(v) for v in "8 14 40 207 211 230 232 374 385 392 406 478 487 491 493 501 516 533 551 552 567 593 611 660 718 812 828 916 947 950 963 1000".split()]) - 1
grid = np.random.default_rng(0).permutation(np.arange(N_TRAIN) % 5)


def held_out(X, ids):
    tr = np.setdiff1d(allv, ids)
    M = Model(X, tr, ids, grid[tr])
    Z = project(Y, tr, ids)
    return diag_pct(M.retrieval(Z[tr], Z[ids])[0])


for w, a, b, o in (("early raw", 0, 1.0, {}), ("sustained poly+eyes", 1.0, 2.9, dict(poly=True, eyes=True))):
    X = S.features(a, b, np.setdiff1d(allv, SILENT), **o)[:N_TRAIN]
    rng = np.random.default_rng(1)
    ref = [held_out(X, rng.choice(np.setdiff1d(allv, SILENT), 32, replace=False)).mean() for _ in range(100)]
    arr[f"silent {w}"] = v = held_out(X, SILENT)
    res[f"silent {w}"] = dict(rank=float(v.mean()), with_sound_mean=float(np.mean(ref)), with_sound_sd=float(np.std(ref)))
    print(w, res[f"silent {w}"], flush=True)

np.savez(out / "explore.npz", **arr)
json.dump(res, open(out / "explore.json", "w"), indent=1)
print(f"done in {time.time() - t0:.0f} s")
