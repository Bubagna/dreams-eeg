"""Choice of the linear models inside the 1000 training videos of subject 1; the test videos are never scored here.

Usage: cv.py OUT.json
Five folds over videos, 200 candidates each, all kept repetitions averaged. For every input and target the configuration with the highest
mean percentile rank is kept.
"""
import itertools
import json
import sys

import numpy as np

from emd import N_TRAIN, Ridge, Space, folds, pct, ranks, unit
from features import EEG, TARGETS, WINDOWS, Eye, targets, video_mean

ALPHAS, DIMS, POWERS = [0.01, 0.1, 1, 10, 100], [32, 128, 512], [0.0, 0.5]
fold, Y = folds(), targets()


def search(X, names):
    """X: training video x feature. Returns {target: [(rank, sd over folds, dim, power, alpha), ...]}."""
    res = {n: {} for n in names}
    for f in range(5):
        tr, va = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
        m = Ridge(X[tr])
        B = m.basis(X[va])
        for n in names:
            for d, p in itertools.product(DIMS, POWERS):
                S = Space(Y[n][tr], d, p)
                A, C = S(Y[n][tr]), unit(S(Y[n][va]))
                for a in ALPHAS:
                    W = m.coef(A, a)
                    r = np.diag(ranks(unit(B @ W + m.my) @ C.T))
                    res[n].setdefault((d, p, a), []).append(pct(r, len(va)).mean())
    return {n: [(float(np.mean(v)), float(np.std(v)), *k) for k, v in r.items()] for n, r in res.items()}


if __name__ == "__main__":
    eeg, eye, table = EEG(1), Eye(1), []
    for whiten in (0.0, 0.1):
        for (w, (a, b)), step in itertools.product(WINDOWS.items(), (2, 4)):
            X = video_mean(eeg.trials(whiten, a, b, step), eeg.row)[:N_TRAIN]
            for n, rows in search(X, TARGETS).items():
                table += [dict(input="eeg", target=n, whiten=whiten, window=w, step=step, pct=r[0], sd=r[1], dim=r[2], power=r[3], alpha=r[4]) for r in rows]
            print("eeg", whiten, w, step, {n: round(max(r["pct"] for r in table if r["input"] == "eeg" and r["target"] == n and (r["whiten"], r["window"], r["step"]) == (whiten, w, step)), 4) for n in TARGETS}, flush=True)
    for (w, (a, b)), step in itertools.product(WINDOWS.items(), (2, 4)):
        X = video_mean(eye.trials(a, b, step), eye.row)[:N_TRAIN]
        for n, rows in search(X, ("semantic", "motion")).items():
            table += [dict(input="eye", target=n, whiten=0.0, window=w, step=step, pct=r[0], sd=r[1], dim=r[2], power=r[3], alpha=r[4]) for r in rows]
    best = {}
    for r in table:
        k = f"{r['input']}/{r['target']}"
        if k not in best or r["pct"] > best[k]["pct"]:
            best[k] = r
    for k, r in best.items():
        print(k, r)
    json.dump({"best": best, "table": table}, open(sys.argv[1], "w"), indent=1)
