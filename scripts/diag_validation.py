"""Shift test of the frozen encoder over the 8 training episodes, each predicted by models that did not see it. Slightly
optimistic, because the configuration was chosen on the same episodes. Usage: diag_validation.py RUN_DIR
"""
import json
import sys

import numpy as np
import torch

from retrieval_data import N_CLIP, N_FRAME, TRAIN_EP, cv_folds, load_frames
from retrieval_metrics import block_bootstrap, rank_matrices, shift_profile, shift_test
from train_encoder import DEV, Targets, eeg_for, position_matched, predict, train
from train_ridge import scores, unit

f = json.load(open(sys.argv[1] + "/frozen.json"))
c, frames, n = f["encoder"], load_frames(TRAIN_EP), N_CLIP
E, at = torch.tensor(eeg_for(c), device=DEV), lambda eps: [TRAIN_EP.index(e) for e in eps]
R, matched, order = np.full((8 * n, 8 * n), np.nan), [], []
for tr, va in cv_folds():
    T = Targets(frames[at(tr)], c)
    Y = T(frames)
    p = np.mean([unit(predict(train(E[at(tr)], torch.tensor(Y[at(tr)], device=DEV), c, s)[0], E[at(va)], c)) for s in f["seeds"]], 0)
    S = scores(p, Y[at(va)].reshape(-1, N_FRAME, c["dim"]), f["level"])
    matched.append(position_matched(S)["pct"])
    Rv = rank_matrices(S, n)["episode"]
    for k in (0, 1):
        a = len(order) * n
        R[a:a + n, a:a + n] = Rv[k * n:(k + 1) * n, k * n:(k + 1) * n]
        order.append(va[k])
t = shift_test(R, n, n)
print("validation, 5-seed ensemble, 8 episodes", {k: {a: round(b, 4) for a, b in v.items()} for k, v in t.items()})
print("95 % interval pct", block_bootstrap(np.diag(R), n, n)["pct"], "| position-matched pct", np.mean(matched))
print("per episode", {e: round(float(1 - (np.diag(R)[i * n:(i + 1) * n] - 1).mean() / (n - 1)), 3) for i, e in enumerate(order)})
print("pct against clip offset", {s: round(v["pct"], 4) for s, v in shift_profile(R, n, n).items()})
