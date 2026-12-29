"""Checks on the video embeddings. Usage: check_siglip.py DIR"""
import sys
from pathlib import Path

import numpy as np

from common import CLIPS_PER_EP

d = Path(sys.argv[1])
F, V, C = (np.load(d / f"{k}_embeddings.npy") for k in ("frame", "clip", "caption"))
for k, x in (("frame", F), ("clip", V), ("caption", C)):
    print(k, x.shape, x.dtype, "NaN/Inf", int((~np.isfinite(x)).sum()), "norm", np.linalg.norm(x, axis=-1).min().round(4), np.linalg.norm(x, axis=-1).max().round(4))
m = F.mean(1)
print("clip = normalised frame mean:", np.abs(m / np.linalg.norm(m, axis=1, keepdims=True) - V).max() < 1e-5)


def retrieval(q, g, name):
    s = q @ g.T
    r = (s > np.diag(s)[:, None]).sum(1)
    print(f"{name}: top-1 {(r == 0).mean():.3f}, top-5 {(r < 5).mean():.3f}, median rank {np.median(r) + 1:.0f} of {len(q)} (chance {1 / len(q):.4f}, {5 / len(q):.4f})")


if len(V) < 5400:
    retrieval(C, V, "caption -> video")
    sys.exit()
v, c, f = V[4860:], C[4860:], F[4860:]
retrieval(c, v, "test caption -> video")
retrieval(v, c, "test video -> caption")
retrieval(np.roll(c, 1, 0), v, "control, captions shifted by one clip")
retrieval(np.random.default_rng(0).permutation(c), v, "control, captions shuffled")
h = lambda x: x / np.linalg.norm(x, axis=1, keepdims=True)
retrieval(h(f[:, ::2].mean(1)), h(f[:, 1::2].mean(1)), "even frames -> odd frames of the same clip (soft ceiling)")
S = v @ v.T
ep = np.arange(540) // CLIPS_PER_EP
for k in (1, 2, 5, 20):
    a = np.diagonal(S, k)[ep[:-k] == ep[k:]]
    print(f"cosine at distance {k}: mean {a.mean():.3f}, 95th {np.percentile(a, 95):.3f}")
far = S[np.abs(np.subtract.outer(np.arange(540), np.arange(540))) > 20]
print(f"cosine of random pairs (> 20 clips apart): mean {far.mean():.3f}, sd {far.std():.3f}, 95th {np.percentile(far, 95):.3f}")
N = S - 2 * np.eye(540)
nn, best = N.argmax(1), N.max(1)
dist = np.abs(nn - np.arange(540))
print(f"nearest other test clip: median cosine {np.median(best):.3f}; it is a neighbour (distance 1) in {(dist == 1).mean():.2f}, within 5 in {(dist <= 5).mean():.2f}")
for t in (0.9, 0.95, 0.97, 0.98, 0.99):
    print(f"test clips with another test clip above {t}: {(best > t).sum()}; also in training: {((v @ V[:4860].T).max(1) > t).sum()}")
i, j = np.unravel_index(np.argsort(np.triu(S, 1), axis=None)[::-1][:15], S.shape)
print("closest test pairs (clip, clip, cosine):", [(int(a) + 4860, int(b) + 4860, round(float(S[a, b]), 3)) for a, b in zip(i, j)])
starts = np.arange(0, 5400, CLIPS_PER_EP)
A = V[starts] @ V[starts].T
print("first clip of each episode, mean cosine between episodes:", round(float(A[~np.eye(20, dtype=bool)].mean()), 3))
print("two test first clips:", round(float(V[4860] @ V[5130]), 3))
