# WARNING (30 Dec 2026): the CineBrain data read here pair EEG and pictures with a wrong clock, so the results are not valid evidence. Video clip i starts at i * 95 * 1001 / 24000 s of film (3.9623 s per clip) and not at 4 * i s. See docs/01-cinebrain-data-check.md.
"""Exploratory: is the output layer that ignores time the reason why the encoder failed on CineBrain? Training episodes only.

Usage: cinebrain_fine.py OUT.json
Frozen CineBrain configuration, five seeds, leave two episodes out over S09E01-08 of subjects 1 and 2; the only change is the output layer
("fine": 0.1 s bins kept in order, as in net.TimedEncoder). The test episodes are never loaded.
"""
import json
import sys
from pathlib import Path

import numpy as np

import net  # sets the path to the CineBrain scripts
import retrieval_data as rd
import torch.nn as nn
from retrieval_metrics import block_bootstrap, rank_matrices, shift_test, summary
from train_ridge import scores, unit

te = net.te
te.N_FRAME = 8
original, c = te.Encoder, net.FROZEN
seeds, n = range(5), rd.N_CLIP


class Fine(net.TimedEncoder):
    def __init__(self, c, n_chan=64):
        super().__init__(c, n_chan, "fine")
        self.head = nn.Linear(c["width"] * 45, c["dim"])  # 4.5 s in bins of 0.1 s


res = {}
for sub, folder in ((1, "cinebrain_sub01"), (2, "cinebrain_sub02_raw")):
    rd.OUT = Path("/srv/projects/DREAMS/data/processed") / folder
    te._eeg.clear()
    frames, eeg = rd.load_frames(rd.TRAIN_EP), te.torch.tensor(te.eeg_for(c), device="cuda")
    at = lambda eps: [rd.TRAIN_EP.index(e) for e in eps]
    for name, cls in (("original", original), ("fine", Fine)):
        te.Encoder = cls
        R, per_seed = np.full((8 * n, 8 * n), np.nan), []
        for tr, va in rd.cv_folds():
            T = te.Targets(frames[at(tr)], c)
            Y = T(frames)
            target, preds = Y[at(va)].reshape(-1, 8, c["dim"]), []
            for s in seeds:
                model, _ = te.train(eeg[at(tr)], te.torch.tensor(Y[at(tr)], device="cuda"), c, s)
                preds.append(unit(te.predict(model, eeg[at(va)], c).mean(1))[:, None])
                per_seed.append(summary(np.diag(rank_matrices(scores(preds[-1], target, "mean"), n)["episode"]), n)["pct"])
            block = rank_matrices(scores(np.mean(preds, 0), target, "mean"), n)["episode"]
            for j, e in enumerate(at(va)):
                R[e * n:(e + 1) * n, e * n:(e + 1) * n] = block[j * n:(j + 1) * n, j * n:(j + 1) * n]
        t = shift_test(R, n, n)["pct"]
        res[f"subject {sub} {name}"] = dict(pct=t["obs"], p=t["p"], null_mean=t["null_mean"], null_sd=t["null_sd"], ci=block_bootstrap(np.diag(R), n, n)["pct"], one_seed=float(np.mean(per_seed)),
                                            per_episode=[summary(np.diag(R)[e * n:(e + 1) * n], n)["pct"] for e in range(8)])
        print(sub, name, res[f"subject {sub} {name}"], flush=True)
json.dump(res, open(sys.argv[1], "w"), indent=1)
