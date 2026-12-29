"""Audio check repeated on the raw EEG (time zero = first TREV marker), with the settings already chosen: 0.3-8 Hz, alpha 0.1.

Season 9 training episodes are the positive control. Season 7 is tested with the season 9 decoder and with its own.
Test episodes are not read.
"""
import os

import numpy as np
from scipy.signal import butter, sosfiltfilt

from common import EPISODES, N_TRAIN_EP, SCRATCH

SUBJ = os.environ.get("SUBJ", "sub01")
RAW50 = SCRATCH / ("raw50" if SUBJ == "sub01" else f"raw50_{SUBJ}")
FS, T, S0, ALPHA = 50, 54000, 80, 0.1
LAGS = np.arange(26)
bp = butter(2, [0.3, 8], "band", fs=FS, output="sos")
z = lambda x: (x - x.mean(-1, keepdims=True)) / (x.std(-1, keepdims=True) + 1e-9)
S7, S9 = list(range(10)), list(range(10, N_TRAIN_EP))


def load(e):
    y = np.load(RAW50 / f"{SUBJ}_{EPISODES[e][1:3]}{EPISODES[e][4:6]}.npy").astype(float)[:, :T]
    x = sosfiltfilt(bp, y, axis=1)
    x -= np.median(x, 0)
    x /= 1.4826 * np.median(np.abs(x), 1, keepdims=True) + 1e-9
    x = z(np.clip(x, -4, 4))
    return np.pad(x, ((0, 0), (0, T - x.shape[1])))


def lagged(x, s):
    return np.concatenate([np.roll(x, -(s + l), axis=1) for l in LAGS])


env = np.load(SCRATCH / "audio_env_50hz.npy").reshape(30, T).astype(np.float64)
Y = z(sosfiltfilt(bp, env, axis=1))
videos = [v for v in range(30) if v not in (18, 19)]
fy = np.conj(np.fft.rfft(Y[videos]))
X = {e: load(e) for e in S7 + S9}
Cxx = {e: (L := lagged(X[e], 0)) @ L.T / T for e in X}
fx = {e: np.fft.rfft(X[e]) for e in X}
xc = {e: np.fft.irfft(fx[e] * np.conj(np.fft.rfft(Y[e])), n=T) / T for e in X}
cxy = lambda e, s: xc[e][:, (s + LAGS) % T].T.ravel()


def fit(group, s):
    A = np.mean([Cxx[e] for e in group], 0)
    return np.linalg.solve(A + ALPHA * np.trace(A) / len(A) * np.eye(len(A)), np.mean([cxy(e, s) for e in group], 0))


def decode(e, w):
    c = np.fft.irfft(np.fft.rfft(z(w @ lagged(X[e], 0))) * fy, n=T) / T
    return c / c.std()


k = np.arange(-15 * FS, 15 * FS + 1)
for name, group in (("season 9 (control)", S9), ("season 7, season 9 decoder", S7)):
    print("==", name)
    pooled = 0
    for e in group:
        c = decode(e, fit([f for f in S9 if f != e], S0))
        own = c[videos.index(e)][k % T]
        pooled = pooled + own / np.sqrt(len(group))
        m = c[:, 60:101].max(1)
        v, j = np.unravel_index(c.argmax(), c.shape)
        print(f"  {EPISODES[e]}: own video max z {own.max():.1f} at {k[own.argmax()] / FS:+.2f} s; at 1.2-2.0 s best video {videos[m.argmax()]} (z {m.max():.1f}), own rank {(m > m[videos.index(e)]).sum() + 1} of 28; "
              f"all videos, all lags: video {videos[v]} z {c[v, j]:.1f} at {(j if j < T // 2 else j - T) / FS:+.1f} s")
    w = (k >= 60) & (k <= 100)
    print(f"  pooled own video: max z {pooled.max():.1f} at {k[pooled.argmax()] / FS:+.2f} s; max z at 1.2-2.0 s {pooled[w].max():.1f}")

shifts = np.arange(-500, 501, 5)
for name, group in (("season 9", S9), ("season 7", S7)):
    W = {e: np.mean([Cxx[f] for f in group if f != e], 0) for e in group}
    inv = {e: np.linalg.inv(A + ALPHA * np.trace(A) / len(A) * np.eye(len(A))) for e, A in W.items()}
    r = []
    for s in shifts:
        tot = sum(cxy(f, s) for f in group)
        q = []
        for e in group:
            w = inv[e] @ (tot - cxy(e, s))
            q.append(w @ cxy(e, s) / np.sqrt(w @ Cxx[e] @ w))
        r.append(np.mean(q))
    r = np.array(r)
    b = r.argmax()
    far = np.abs(shifts - shifts[b]) > 2 * FS
    print(f"== {name}, own decoder, shift scan +-10 s: best {shifts[b] / FS:+.1f} s, r {r[b]:.4f}, z {(r[b] - r[far].mean()) / r[far].std():.1f}; next best outside 2 s: r {r[far].max():.4f}; r at +1.6 s {r[shifts == 80][0]:.4f}")
