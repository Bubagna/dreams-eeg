"""Exploratory, added after seeing the cuts: at what time, with respect to the film clock, does the EEG answer to a cut? No clip is identified here.

1. Decoder of the cuts from the 64 channels at a single moment, for each delay from -0.6 to +1 s, leave one episode out. A response of the brain cannot start before the cut, so
   the delay at which the cuts become readable shows how well the clock of the pictures agrees with the clock of the EEG.
2. Decoder with all the delays together: delay of the best match for every episode and for its two halves.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, sosfiltfilt

from base import FPS, FS, N_RIGHT, RUNS, S9, SCRATCH, eeg, save
from ridge import without_sound

cuts = np.load(SCRATCH / "cuts_s9.npz")
sos = butter(2, [1, 30], "band", fs=FS, output="sos")
n, ONE, res = 107700, np.arange(-60, 101, 2), {}
z = lambda x: (x - x.mean(-1, keepdims=True)) / x.std(-1, keepdims=True)


def film_time(c, N=N_RIGHT):
    j = np.round((c + 0.0625) * 8).astype(int)
    t = lambda k: (N * (k // 32) + 3 * (k % 32)) / FPS
    return (t(j) + t(j - 1)) / 2


def solve(C, b, a=0.1):
    return np.linalg.solve(C + a * np.trace(C) / len(C) * np.eye(len(C)), b)


for s in ("new1", "sub01", "sub02", "sub06"):
    X, Y = {}, {}
    for e in S9:
        X[e] = z(sosfiltfilt(sos, without_sound(eeg(s, e).astype(np.float64), e), axis=1)[:, :n])
        v = np.bincount(np.round(film_time(cuts[f"ep{int(e[4:6])}"]) * FS).astype(int), minlength=n)[:n].astype(float)
        Y[e] = z(sosfiltfilt(sos, gaussian_filter1d(v, 2)))
    C = {e: X[e] @ X[e].T / n for e in S9}
    xc = {e: np.fft.irfft(np.fft.rfft(X[e]) * np.conj(np.fft.rfft(Y[e])), n=n) / n for e in S9}
    inv = {o: np.linalg.inv((A := np.mean([C[e] for e in S9 if e != o], 0)) + 0.01 * np.trace(A) / 64 * np.eye(64)) for o in S9}

    def single(k):
        out = []
        for o in S9:
            w = inv[o] @ np.mean([xc[e][:, k % n] for e in S9 if e != o], 0)
            out.append(w @ xc[o][:, k % n] / np.sqrt(w @ C[o] @ w))
        return float(np.mean(out))

    curve = [single(k) for k in ONE]
    null = np.array([single(k) for k in range(1000, n - 1000, 97)])
    L = np.arange(-60, 81, 4)
    R = {e: np.concatenate([np.roll(X[e], -l, axis=1) for l in L]).astype(np.float32) for e in S9}
    G, b = {e: R[e] @ R[e].T / n for e in S9}, {e: R[e] @ Y[e].astype(np.float32) / n for e in S9}
    K, best = np.arange(-300, 301), {}
    tot = 0
    for o in S9:
        p = z(solve(np.mean([G[e] for e in S9 if e != o], 0), np.mean([b[e] for e in S9 if e != o], 0)) @ R[o])
        c = np.fft.irfft(np.fft.rfft(p) * np.conj(np.fft.rfft(Y[o])), n=n) / n
        c /= c.std()
        tot = tot + c / np.sqrt(8)
        h = []
        for m in (slice(0, n // 2), slice(n // 2, n)):
            q = np.fft.irfft(np.fft.rfft(p[m]) * np.conj(np.fft.rfft(Y[o][m])), n=n // 2)
            q /= q.std()
            h.append([round(float(q[K % (n // 2)].max()), 1), float(K[q[K % (n // 2)].argmax()] / FS)])
        best[o] = [round(float(c[K % n].max()), 1), float(K[c[K % n].argmax()] / FS), *h]
    res[s] = {"delay_s": (ONE / FS).tolist(), "r": curve, "null_mean": float(null.mean()), "null_sd": float(null.std()), "episodes": best,
              "pooled": [float(tot[K % n].max()), float(K[tot[K % n].argmax()] / FS)]}
    print(s, "single moment, z:", " ".join(f"{k / 100:+.2f}:{(v - null.mean()) / null.std():.1f}" for k, v in zip(ONE, curve)))
    print("   all delays, pooled z", res[s]["pooled"], "episodes", best, flush=True)
save("timing.json", res)
