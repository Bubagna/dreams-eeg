"""Where does the encoder lose the information that the ridge finds? Ridge on what each step of the encoder leaves, training videos only.

Usage: diag_linear.py OUT.json     Same five folds; dimension, target whitening and alpha chosen as in cv.py for every row.
"""
import json
import sys

import numpy as np

import net
from cv import search
from emd import N_TRAIN, zscored
from features import EEG, video_mean

e, res = EEG(1), {}
c = net.clean(e.eeg, e.t).cpu().numpy()
z = zscored(e.eeg, e.t, 0.1)[:, :, 10:360]


def run(name, x):
    X = video_mean(x.reshape(len(x), -1), e.row)[:N_TRAIN]
    best = max(search(X, ("semantic",))["semantic"])
    res[name] = dict(zip(("pct", "sd", "dim", "power", "alpha"), best))
    print(f"{name:70s} {best}", flush=True)


b = lambda x, n: x[:, :, : x.shape[2] // n * n].reshape(len(x), x.shape[1], -1, n).mean(-1)
run("input of the encoder, 40 ms bins", b(c, 4))
run("input of the encoder, 100 ms bins", b(c, 10))
run("input of the encoder, 0.5 s bins, order kept", b(c, 50)[:, :, :6])
run("input of the encoder, mean over 3 s (what a shared output layer leaves)", c[:, :, :300].mean(-1, keepdims=True))
run("z-scored input, 40 ms bins", b(z, 4))
run("z-scored input, mean over 3 s", z[:, :, :300].mean(-1, keepdims=True))
json.dump(res, open(sys.argv[1], "w"), indent=1)
