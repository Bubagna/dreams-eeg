"""Cross-validation of the encoder inside the training videos of subject 1. "frozen" is the CineBrain configuration as it is; the others are
the fixed list of the protocol. Usage: enc_cv.py OUT.json [1 or 2]   (list of the protocol, or diagnostic list of amendment 3)"""
import json
import sys
import time

import numpy as np

import net
from emd import N_TRAIN, Space, average, folds, pct, ranks, unit, zscored
from features import EEG, targets

LIST = {
    "frozen": {}, "zscore": {"input": "z"}, "dim128": {"dim": 128}, "steps2000": {"steps": 2000}, "avg": {"avg": 6},
    "reg": {"wd": 0.5, "drop": 0.7, "chan_drop": 0.3, "noise": 0.3}, "z_avg": {"input": "z", "avg": 6}, "z_avg_2000": {"input": "z", "avg": 6, "steps": 2000},
    "z_avg_128": {"input": "z", "avg": 6, "dim": 128}, "z_avg_reg_2000": {"input": "z", "avg": 6, "steps": 2000, "wd": 0.5, "drop": 0.7, "chan_drop": 0.3, "noise": 0.3}}

LIST2 = {
    "flat": {"head": "flat"}, "fine": {"head": "fine"}, "fine_avg": {"head": "fine", "avg": 6}, "linear": {"head": "linear"}, "linear_avg": {"head": "linear", "avg": 6},
    "z_flat_avg": {"input": "z", "head": "flat", "avg": 6}, "z_fine": {"input": "z", "head": "fine"}, "z_fine_avg": {"input": "z", "head": "fine", "avg": 6},
    "z_fine_avg_128": {"input": "z", "head": "fine", "avg": 6, "dim": 128},
    "z_fine_avg_reg": {"input": "z", "head": "fine", "avg": 6, "wd": 0.5, "drop": 0.7, "chan_drop": 0.3, "noise": 0.3},
    "z_linear_avg": {"input": "z", "head": "linear", "avg": 6}}


def inputs(kind, e):
    if kind == "z":
        return net.torch.tensor(zscored(e.eeg, e.t, 0.1)[:, :, 10:360], device=net.DEV)
    return net.clean(e.eeg, e.t)


def split(o):
    """Settings of the network, averaging of the input, kind of input."""
    return {**net.FROZEN, **{k: v for k, v in o.items() if k not in ("avg", "input", "head")}}, o.get("avg", 0), o.get("input", "clean")


if __name__ == "__main__":
    e, Y, fold, res = EEG(1), targets()["semantic"], folds(), {}
    LIST = LIST2 if sys.argv[2:] == ["2"] else LIST
    for kind in ("clean", "z"):
        X = inputs(kind, e)
        for name, o in LIST.items():
            c, avg, k = split(o)
            if k != kind:
                continue
            t0, single, six = time.time(), [], []
            for f in range(5):
                tr, va = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
                S = Space(Y[tr], c["dim"], c["power"])
                Z, it, iv = S(Y[:N_TRAIN]), np.flatnonzero(np.isin(e.row, tr)), np.flatnonzero(np.isin(e.row, va))
                C, preds = unit(Z[va]), []
                for seed in range(3):
                    p = net.predict(net.fit(X[it], e.row[it], Z, c, seed, avg, o.get("head", "mean")), X[iv])
                    preds.append(p)
                    single.append(pct(np.diag(ranks(unit(average(p, e.row[iv], N_TRAIN)[0][va]) @ C.T)), len(va)).mean())
                six.append(pct(np.diag(ranks(unit(average(np.mean(preds, 0), e.row[iv], N_TRAIN)[0][va]) @ C.T)), len(va)).mean())
            res[name] = dict(options=o, one_seed=float(np.mean(single)), ensemble=float(np.mean(six)), folds=[float(v) for v in six], seconds=time.time() - t0)
            print(name, res[name], flush=True)
        del X
    json.dump(res, open(sys.argv[1], "w"), indent=1)
