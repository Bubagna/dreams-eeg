"""Exploratory follow-up on the slow late signal (amendment 1). Usage: followup.py SUBJECT OUT_DIR"""
import json
import sys
import time
from pathlib import Path

from sem import *
from emd import FRONTAL, OCCIPITAL, boot, channel_group

sub, out = int(sys.argv[1]), Path(sys.argv[2])
assert not (out / "followup.json").exists()
S, t0, V, R2, null = Subject(sub), time.time(), {}, {}, np.zeros(1000)
Y, CAT = np.load(ROOT / "targets/semantic.npy").astype(float)[:N_TRAIN], categories()[0][:N_TRAIN].astype(float)
names = json.load(open(ROOT / f"sub-{sub:02}/info.json"))["eeg"]["ch_names"]
groups = {"occipital": channel_group(names, OCCIPITAL), "frontal": channel_group(names, FRONTAL), "temporal": channel_group(names, ("T", "TP", "FT", "TTP", "FTT"))}
groups = {k: [v[i] for i in np.linspace(0, len(v) - 1, 18).round().astype(int)] for k, v in groups.items()}
print({k: [names[i] for i in v] for k, v in groups.items()})
mean = lambda x: x.mean(-1, keepdims=True)
W = {"eyes removed": dict(eyes=True), "mean of the window": dict(eyes=True, pre=mean), "without its mean": dict(eyes=True, pre=lambda x: detrend(x, 0)),
     "without its line": dict(eyes=True, pre=lambda x: detrend(x, 1)), "eyes and squares removed": dict(eyes="squares"),
     **{f"{k} channels": dict(eyes=True, pre=lambda x, v=v: x[:, v]) for k, v in groups.items()}}
A = {}
for r in range(5):
    fold = folds(seed=100 + r)
    for f in range(K):
        tr, va = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
        Z = project(Y, tr, va)
        early = Model(S.features(0, 1.0, tr, eyes=True)[:N_TRAIN], tr, va, fold[tr])

        def score(name, X):
            M = Model(X, tr, va, fold[tr])
            V.setdefault(name, np.zeros((5, N_TRAIN)))[r, va] = diag_pct(M.retrieval(Z[tr], Z[va])[0])
            A.setdefault(name, []).append(float(np.nanmean(auc(M.labels(CAT[tr], None)[0], CAT[va] > 0.5))))
            return M

        for n, o in W.items():
            X = S.features(1.0, 2.9, tr, **o)[:N_TRAIN]
            M = score(n, X)
            if n == "eyes removed" and r == 0:
                rng = np.random.default_rng(1000)
                for i in range(1000):
                    q = Z[restricted_permutation(fold, rng)]
                    null[i] += diag_pct(M.retrieval(q[tr], q[va])[0]).mean() / K
            if n in ("eyes removed", "mean of the window"):
                X, r2, _ = remove(early, X)
                score(n + ", minus what 0-1.0 s predicts", X)
                R2.setdefault(n, []).append(float(r2))
        print(r, f, f"{time.time() - t0:.0f} s", flush=True)
res = {k: dict(rank=float(v.mean()), ci=boot(v.mean(0)), auc=float(np.mean(A[k]))) for k, v in V.items()}
res["eyes removed"].update(p=float((1 + (null >= V["eyes removed"].mean()).sum()) / 1001), null_sd=float(null.std()))
res["R2 of the late signal predicted by 0-1.0 s"] = {k: float(np.mean(v)) for k, v in R2.items()}
np.savez(out / "followup.npz", null=null, **V)
json.dump(res, open(out / "followup.json", "w"), indent=1)
for k, v in res.items():
    print(k, v)
