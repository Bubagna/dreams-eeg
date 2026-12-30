# WARNING (30 Dec 2026): the times of the cuts used here are wrong. Video clip i starts at i * 95 * 1001 / 24000 s of film (3.9623 s per clip) and not at 4 * i s. See docs/01-cinebrain-data-check.md.
"""Second alignment test: average the EEG around film cuts. Training episodes only.

A cut evokes a visual response, so the averaged EEG should stand out at a fixed lag after the true cut time.
"""
import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

from common import CLIPS_PER_EP, N_TRAIN_EP, SCRATCH, SEG_PER_EP

FS, W = 50, 12 * 50
T = CLIPS_PER_EP * 4 * FS
eps = np.arange(N_TRAIN_EP)
rng = np.random.default_rng(0)
bp = butter(2, [1, 12], "band", fs=FS, output="sos")


def load_eeg(e):
    raw = np.load(SCRATCH / "eeg_1000hz_uv.npy", mmap_mode="r")[e * SEG_PER_EP:(e + 1) * SEG_PER_EP]
    x = raw.transpose(1, 0, 2).reshape(64, -1).astype(np.float64)
    x = sosfiltfilt(bp, resample_poly(x - np.median(x, 1, keepdims=True), 1, 20, axis=1), axis=1)
    x -= np.median(x, 0)
    tr = x.reshape(64, -1, 40)
    x = (tr - np.median(tr, 1, keepdims=True)).reshape(64, -1)
    s = 1.4826 * np.median(np.abs(x), 1, keepdims=True) + 1e-9
    return np.clip(x / s, -4, 4)


g = np.load(SCRATCH / "gray_frames.npy")[: N_TRAIN_EP * CLIPS_PER_EP].astype(np.float32)
# 33 frames per clip at 8 fps: the last one falls on the next clip's first
g = g[:, :32].reshape(N_TRAIN_EP, CLIPS_PER_EP * 32, -1)
d = np.abs(np.diff(g, axis=1, prepend=g[:, :1])).mean(-1)
cuts = []
for e in eps:
    c = np.flatnonzero((d[e] > 20) & (d[e] >= np.roll(d[e], 1)) & (d[e] > np.roll(d[e], -1)))
    c = c[np.r_[True, np.diff(c) > 4]]
    cuts.append(np.round(c / 8 * FS).astype(int))
print("cuts per episode", [len(c) for c in cuts])

eeg = np.stack([load_eeg(e) for e in eps])
fx = np.fft.rfft(eeg, axis=-1)
lags = np.arange(-W, W + 1)


def erp(e, events):
    imp = np.zeros(T)
    imp[events] = 1
    a = np.fft.irfft(fx[e] * np.conj(np.fft.rfft(imp)), n=T, axis=-1) / len(events)
    return a[:, lags % T]


def z_curve(E):
    p = np.sqrt((E ** 2).mean(0))
    p = np.convolve(p, np.ones(5) / 5, "same")
    return (p - np.median(p)) / (1.4826 * np.median(np.abs(p - np.median(p))))


E = np.stack([erp(e, cuts[e]) for e in eps])
n = np.array([len(c) for c in cuts])
G = np.tensordot(n / n.sum(), E, 1)
zc = z_curve(G[:, 5:-5]); L = lags[5:-5] / FS
o = np.argsort(zc)[::-1][:12]
print("group response strength (robust z), top lags:", [(round(float(L[i]), 2), round(float(zc[i]), 1)) for i in o])
print("curve -3..+3 s:", " ".join(f"{l:+.1f}:{v:.1f}" for l, v in zip(L[::5], zc[::5]) if abs(l) <= 3))
null = []
for _ in range(100):
    s = [(c + rng.integers(15 * FS, T - 15 * FS)) % T for c in cuts]
    null.append(z_curve(np.tensordot(n / n.sum(), np.stack([erp(e, s[e]) for e in eps]), 1)[:, 5:-5]).max())
print(f"null (events shifted at random per episode, 100x): max z mean {np.mean(null):.1f}, 95th {np.percentile(null, 95):.1f}, max {np.max(null):.1f}")

# per-episode timing: match each episode's average to the leave-one-out template around the group peak
pk = int(np.argmax(zc)) + 5
win = np.arange(-10, 26) + pk
win = win[(win >= 0) & (win < len(lags))]
res = []
for e in eps:
    tpl = np.tensordot(np.delete(n, e) / np.delete(n, e).sum(), np.delete(E, e, 0), 1)[:, win]
    r = np.array([np.corrcoef(tpl.ravel(), E[e][:, win + s].ravel())[0, 1] if win[0] + s >= 0 and win[-1] + s < len(lags) else -1
                  for s in range(-250, 251)])
    res.append((round((r.argmax() - 250) / FS, 2), round(r.max(), 2), round(r[250], 2)))
print("per-episode (best extra shift s, r there, r at group peak):", res)
np.savez(SCRATCH / "cut_erp.npz", erp=E, n=n, lags=lags / FS)
