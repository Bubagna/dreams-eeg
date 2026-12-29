"""Encoder on subjects 1 and 2 together: mean of the two ranks clip by clip. Usage: combine_subjects.py RUN1 RUN2 OUT.json

Null: the same circular shift for both subjects, because they saw the same videos; bootstrap with the same 80 s blocks.
"""
import json
import sys

import numpy as np

from retrieval_metrics import rank_matrices

N = 269
S = [np.load(f"{r}/test_scores.npz") for r in sys.argv[1:3]]
rng, out = np.random.default_rng(0), {}
MIN, i = 5, np.arange(N)
for name in ("encoder ensemble", "pairs shuffled ensemble", "pairs shifted ensemble", "ridge", "audio ensemble"):
    prof, clip = [], []  # subject x episode x shift, subject x episode x clip
    for s in S:
        R = 1 - (rank_matrices(s[name].astype(np.float64), N)["episode"] - 1) / (N - 1)
        B = [R[a:a + N, a:a + N] for a in (0, N)]
        prof.append([[b[i, (i + d) % N].mean() for d in range(N)] for b in B])
        clip.append([np.diag(b) for b in B])
    prof, clip = np.array(prof), np.array(clip)
    d = rng.integers(MIN, N - MIN + 1, (20000, 2))
    null = {"sub01": prof[0], "sub02": prof[1], "both": prof.mean(0)}
    start = rng.integers(0, N, (5000, 2, int(np.ceil(N / 20))))
    idx = ((start[..., None] + np.arange(20)) % N).reshape(5000, 2, -1)[..., :N]
    out[name] = {}
    for k, p in null.items():
        c = {"sub01": clip[0], "sub02": clip[1], "both": clip.mean(0)}[k]
        q = (p[0, d[:, 0]] + p[1, d[:, 1]]) / 2
        obs = p[:, 0].mean()
        b = np.stack([c[e][idx[:, e]] for e in (0, 1)]).mean((0, 2))
        out[name][k] = dict(pct=float(obs), p=float((1 + (q >= obs - 1e-12).sum()) / 20001), null_mean=float(q.mean()), null_sd=float(q.std()),
                            ci=np.percentile(b, [2.5, 97.5]).tolist(), smallest_80=float(q.mean() + 2.485 * q.std()), per_episode=p[:, 0].tolist())
        v = out[name][k]
        print(f"{name:24s} {k:5s} pct {v['pct']:.4f} [{v['ci'][0]:.4f}, {v['ci'][1]:.4f}] p {v['p']:.4f} null sd {v['null_sd']:.4f} seen 80 % of the time from {v['smallest_80']:.4f} per episode {np.round(p[:, 0], 3).tolist()}")
json.dump(out, open(sys.argv[3], "w"), indent=1)
