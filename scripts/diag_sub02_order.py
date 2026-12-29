"""Where in the raw recordings of subject 2 does each 8 s piece of the released sub-0002 EEG come from? Timing only, no videos."""
import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

from common import EPISODES, SCRATCH, SEG_PER_EP

FS, N, W = 50, 2 ** 16, 400
bp = butter(2, [1, 12], "band", fs=FS, output="sos")


def norm(x):
    x = sosfiltfilt(bp, x, axis=1)[:60]
    x = x - x.mean(0)
    return np.clip(x / (1.4826 * np.median(np.abs(x), 1, keepdims=True) + 1e-9), -4, 4)


R = {}
for f in sorted((SCRATCH / "raw50_sub02").glob("*.npy")):
    x = norm(np.load(f).astype(float))
    e = np.cumsum(np.r_[0, (x ** 2).sum(0)])
    R[f.stem] = np.fft.rfft(x, N).astype(np.complex64), np.sqrt(e[W:] - e[:-W])


def scan(name, A, i):
    x = np.asarray(A[i * SEG_PER_EP:(i + 1) * SEG_PER_EP]).transpose(1, 0, 2).reshape(64, -1).astype(np.float64)
    x = norm(resample_poly(x - np.median(x, 1, keepdims=True), 1, 20, axis=1))
    hits = []
    for a in range(0, x.shape[1] - W + 1, 1600):  # one 8 s piece every 32 s
        p = x[:, a:a + W]
        P, best = np.conj(np.fft.rfft(p, N)), []
        for r, (Q, e) in R.items():
            c = np.fft.irfft((Q * P).sum(0), N)[:len(e)] / (e * np.sqrt((p ** 2).sum()) + 1e-9)
            k = int(c.argmax())
            best.append((c[k], r[-4:], k / FS))
        best.sort(reverse=True)
        hits.append((a / FS, *best[0], best[1][0]))
    print(f"{name}: released time -> raw recording, time, r (second best r)")
    print("   " + "; ".join(f"{t:.0f} -> {r} {k:.1f} ({c:.2f}, {c2:.2f})" for t, c, r, k, c2 in hits), flush=True)


rel = np.load(SCRATCH / "eeg_1000hz_uv_sub02_s9.npy", mmap_mode="r")
for i in range(10):
    scan(f"sub-0002 {EPISODES[10 + i]}", rel, i)
# continuity across the borders of the 0.8 s segments: jump at the border over the usual step inside
for i in range(0, 13500, 1350):
    v = np.asarray(rel[i:i + 1350, :60]).astype(float)
    inside = np.median(np.abs(np.diff(v, axis=2)))
    print(EPISODES[10 + i // 1350], "border jump / inside step", round(float(np.median(np.abs(v[1:, :, 0] - v[:-1, :, -1])) / inside), 2))
