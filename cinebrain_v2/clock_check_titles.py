"""Independent check of the picture clock: the title sequence is the same film in every episode, so its position in
the pictures (nominal 4 s per clip) and in the sound gives the ratio of the two clocks. No EEG. Usage: SEASON_INDEX"""
import sys
import numpy as np
from pathlib import Path
s = int(sys.argv[1]) * 10; S = Path.home() / "dreams/scratch"; NC, W = 100, 16
g = np.load(S / "gray_frames.npy", mmap_mode="r"); a = np.load(S / "audio_env_50hz.npy").reshape(30, -1)

def allcorr(A, B, n):
    """normalised correlation of every window of A with every window of B (length n), from running sums along the diagonals"""
    A, B = A - A.mean(), B - B.mean(); G = A @ B.T; m = len(A) - n + 1
    C = np.zeros((len(A) + 1, len(B) + 1))
    for i in range(len(A)): C[i + 1, 1:] = C[i, :-1] + G[i]
    num = C[n:, n:] - C[:m, :m]; p = A.shape[1]
    st = lambda X: [np.convolve(q, np.ones(n), "valid") for q in (X.sum(1), (X ** 2).sum(1))]
    (sa, qa), (sb, qb) = st(A), st(B); N = n * p
    return (num - np.outer(sa, sb) / N) / np.sqrt(np.outer(qa - sa ** 2 / N, qb - sb ** 2 / N) + 1e-9)

def locate(X, fs):
    n = W * fs; R = [allcorr(X[0], x, n) for x in X]
    i = int(np.median([r.max(1) for r in R[1:]], 0).argmax())
    return i / fs, np.array([r[i].argmax() / fs for r in R]), np.array([r[i].max() for r in R])

V = []
for e in range(s, s + 10):
    f = np.asarray(g[e * 270:e * 270 + NC, :32]).astype(np.float64); f = f.reshape(NC * 32, -1)
    V.append(f[:, :f.shape[1] // 8 * 8].reshape(len(f), -1, 8).mean(2))
A = [np.log(a[e, :NC * 200] + 1e-3 * a[e].max()).reshape(-1, 5).mean(1)[:, None] for e in range(s, s + 10)]
(va, pv, cv), (aa, pa, ca) = locate(V, 8), locate(A, 10); ok = (cv > .7) & (ca > .7)
print("season", ("7", "9", "11")[s // 10], "ref", va, aa, "\n pic", pv, cv.round(2), "\n snd", pa, ca.round(2))
if ok.sum() > 2:
    b, c = np.polyfit(pv[ok], pa[ok], 1)
    print("  slope sound/picture %.5f (95 frames 0.99057, 4 s 1.00000) residual %.3f n %d span %.0f s" % (b, (pa[ok] - b * pv[ok] - c).std(), ok.sum(), np.ptp(pv[ok])))
