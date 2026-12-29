"""Which raw recording does each released EEG episode come from, and with which start time (relative to the first TREV)?"""
import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

from common import EPISODES, SCRATCH, SEG_PER_EP

FS, N = 50, 2 ** 17
bp = butter(2, [1, 12], "band", fs=FS, output="sos")


def norm(x):
    x = sosfiltfilt(bp, x, axis=1)
    x = x - x.mean(0)
    s = 1.4826 * np.median(np.abs(x), 1, keepdims=True) + 1e-9
    x = np.clip(x / s, -4, 4)
    return x / np.sqrt((x ** 2).sum(1, keepdims=True))


rel = np.load(SCRATCH / "eeg_1000hz_uv.npy", mmap_mode="r")
names = [f"sub01_{e[1:3]}{e[4:6]}" for e in EPISODES]
R = {n: np.fft.rfft(norm(np.load(SCRATCH / f"raw50/{n}.npy").astype(float)), N) for n in names if (SCRATCH / f"raw50/{n}.npy").exists()}
print("raw recordings", len(R))
for e, name in enumerate(names):
    x = rel[e * SEG_PER_EP:(e + 1) * SEG_PER_EP].transpose(1, 0, 2).reshape(64, -1).astype(np.float64)
    P = np.fft.rfft(norm(resample_poly(x - np.median(x, 1, keepdims=True), 1, 20, axis=1)), N)
    res = []
    for r, Q in R.items():
        c = np.fft.irfft((Q * np.conj(P)).sum(0), N) / 64
        k = int(c.argmax())
        res.append((c[k], r, (k if k < N // 2 else k - N) / FS))
    res.sort(reverse=True)
    print(f"released {EPISODES[e]}: best raw {res[0][1]} r {res[0][0]:.3f} start {res[0][2]:+.2f} s | second {res[1][1]} r {res[1][0]:.3f}")
