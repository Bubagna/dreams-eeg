"""Apply the audio decoder fitted on season 9 EEG to every training episode and look for its video and offset.

EEG index minus video time is compared with videoStartTime (trigger to video onset) from the behavioural files.
"""
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

from common import CLIPS_PER_EP, N_TRAIN_EP, SCRATCH, SEG_PER_EP

FS, T = 50, CLIPS_PER_EP * 200
LAGS, ALPHA, S0 = np.arange(0, 26), float(sys.argv[3]), 80
bp = butter(2, [float(v) for v in sys.argv[1:3]], "band", fs=FS, output="sos")
z = lambda x: (x - x.mean(-1, keepdims=True)) / (x.std(-1, keepdims=True) + 1e-9)
SEASON9 = range(10, N_TRAIN_EP)


def load_eeg(e):
    raw = np.load(SCRATCH / "eeg_1000hz_uv.npy", mmap_mode="r")[e * SEG_PER_EP:(e + 1) * SEG_PER_EP]
    x = raw.transpose(1, 0, 2).reshape(64, -1).astype(np.float64)
    x = sosfiltfilt(bp, resample_poly(x - np.median(x, 1, keepdims=True), 1, 20, axis=1), axis=1)
    x -= np.median(x, 0)
    tr = x.reshape(64, -1, 40)
    x = (tr - np.median(tr, 1, keepdims=True)).reshape(64, -1)
    x /= 1.4826 * np.median(np.abs(x), 1, keepdims=True) + 1e-9
    return z(np.clip(x, -4, 4))


def lagged(x, s):
    return np.concatenate([np.roll(x, -(s + l), axis=1) for l in LAGS])


env = np.load(SCRATCH / "audio_env_50hz.npy").reshape(30, T).astype(np.float64)
Y = z(sosfiltfilt(bp, env, axis=1))
videos = [v for v in range(30) if v not in (18, 19)]
fy = np.conj(np.fft.rfft(Y[videos]))
X = [load_eeg(e) for e in range(N_TRAIN_EP)]
stats = {e: ((L := lagged(X[e], S0)) @ L.T / T, L @ Y[e] / T) for e in SEASON9}


def decoder(exclude):
    A = np.mean([stats[e][0] for e in SEASON9 if e != exclude], 0)
    b = np.mean([stats[e][1] for e in SEASON9 if e != exclude], 0)
    return np.linalg.solve(A + ALPHA * np.trace(A) / len(A) * np.eye(len(A)), b)


beh = {}
for i in range(20):
    rows = list(csv.DictReader(open(Path(sys.argv[4]) / f"sub01_{i + 1}.csv", encoding="utf-8", errors="replace")))
    beh[i] = float(rows[0]["videoStartTime"])
print(f"band {sys.argv[1:3]}, alpha {ALPHA}. offset = EEG index time - video time")
print("ep | own video, |offset|<15 s: r, z, offset | videoStartTime | best video over all lags: r, z, offset")
got = []
for e in range(N_TRAIN_EP):
    p = z(decoder(e) @ lagged(X[e], 0))
    # c[v, k] = corr of the decoded envelope at t + k with the envelope of video v at t
    c = np.fft.irfft(np.fft.rfft(p) * fy, n=T, axis=-1) / T
    sd = c.std()
    own = np.r_[c[videos.index(e)][-15 * FS:], c[videos.index(e)][: 15 * FS]]
    k = own.argmax()
    v, j = np.unravel_index(c.argmax(), c.shape)
    got.append(((k - 750) / FS, own[k] / sd))
    print(f"{e:2d} | {own[k]:.3f} {own[k] / sd:4.1f} {(k - 750) / FS:+6.2f} s | {beh[e]:.2f} | video {videos[v]:2d} {c[v, j]:.3f} {c[v, j] / sd:4.1f} {(j if j < T // 2 else j - T) / FS:+8.2f} s")
ok = [e for e in range(N_TRAIN_EP) if got[e][1] > 5]
d = np.array([got[e][0] - beh[e] for e in ok])
print("episodes with z > 5:", ok, "offset - videoStartTime:", np.round(d, 2), "mean %.3f sd %.3f" % (d.mean(), d.std()))
if len(ok) > 2:
    print("correlation of offset with videoStartTime:", np.corrcoef([got[e][0] for e in ok], [beh[e] for e in ok])[0, 1])
