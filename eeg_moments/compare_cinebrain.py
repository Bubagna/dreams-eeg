"""What differs between the two retrieval tasks: number of candidates and similarity of the candidates. No EEG is used for a new test.

Usage: compare_cinebrain.py OUT.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from emd import ROOT, pct, ranks, unit

CB = Path("/srv/projects/DREAMS/data/processed/cinebrain_sub01")
out, rng = {}, np.random.default_rng(0)
for name in ("encoder_final", "encoder_final_sub02"):
    s = np.load(Path.home() / f"dreams/runs/{name}/test_scores.npz")["encoder ensemble"].astype(np.float64)
    v = []
    for _ in range(2000):
        i = np.sort(rng.choice(len(s), 102, replace=False))
        r = np.diag(ranks(s[np.ix_(i, i)]))
        v.append((pct(r, 102).mean(), (r <= 1).mean(), (r <= 5).mean()))
    out[name] = dict(all_candidates_rank=float(pct(np.diag(ranks(s)), len(s)).mean()), with_102_candidates=dict(zip(("rank", "top1", "top5"), np.mean(v, 0).tolist())))

t = pd.read_csv(CB / "index_s9.csv", usecols=lambda c: c != "caption")
cap = np.load(CB / "siglip2/caption_embeddings.npy")[t.siglip_row.to_numpy()].astype(np.float64)
tr, te = cap[(t.split == "train").to_numpy()], cap[(t.split == "test").to_numpy()]
one = np.load(ROOT / "targets/human_each.npy").astype(np.float64)


def crowd(train, test, n=102, draws=200):
    """Cosine of every candidate with the others and with its nearest one, before and after removing the training mean."""
    res = []
    for _ in range(draws):
        x = test[rng.choice(len(test), n, replace=False)]
        row = []
        for m in (0, train.mean(0)):
            c = unit(x - m) @ unit(x - m).T
            np.fill_diagonal(c, np.nan)
            row += [np.nanmean(c), np.nanmax(c, 1).mean()]
        res.append(row)
    return dict(zip(("mean_cosine", "nearest_cosine", "mean_cosine_centred", "nearest_cosine_centred"), np.mean(res, 0).tolist()))


out["similarity of 102 candidates, one text each"] = {"CineBrain test captions": crowd(tr, te), "EEG Moments test descriptions": crowd(one[:1000, 0], one[1000:, 0])}
json.dump(out, open(sys.argv[1], "w"), indent=1)
print(json.dumps(out, indent=1))
