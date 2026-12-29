"""The released EEG of sub-0002 fails the audio check. Is it the code or the data? No training, no encoder, no retrieval.

1. same audio check on the released EEG of subject 1 (known to work): tests the code;
2. which raw recording (subjects 1, 2, 6) does each released sub-0002 season 9 episode match, and with which start;
3. is it equal to the released EEG of sub-0001 or sub-0005.
"""
import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

from common import EPISODES, SCRATCH, SEG_PER_EP

rel = np.load(SCRATCH / "eeg_1000hz_uv_sub02_s9.npy", mmap_mode="r")
old = np.load(SCRATCH / "eeg_1000hz_uv.npy", mmap_mode="r")
print("== 1. audio check, code of prepare_eeg_s9_sub02.py, released EEG of subject 1")
src = open("scripts/prepare_eeg_s9_sub02.py").read()
a, b = src.index("# audio check, settings"), src.index("valid = zp > 5")
ns = dict(np=np, butter=butter, resample_poly=resample_poly, sosfiltfilt=sosfiltfilt, SCRATCH=SCRATCH, EPISODES=EPISODES, CLIPS_PER_EP=270, N_EEG=64,
          N_TRAIN_EP=18, S9=range(10, 18), delay={e: 0.0 for e in range(10, 20)},
          episode=lambda e: np.asarray(old[e * SEG_PER_EP:(e + 1) * SEG_PER_EP]).transpose(1, 0, 2).reshape(64, -1).astype(np.float64))
exec(src[a:b], ns)

print("== 2. raw recordings", flush=True)
FS, N = 50, 2 ** 17
bp = butter(2, [1, 12], "band", fs=FS, output="sos")


def norm(x):
    x = sosfiltfilt(bp, x, axis=1)
    x = x - x.mean(0)
    x = np.clip(x / (1.4826 * np.median(np.abs(x), 1, keepdims=True) + 1e-9), -4, 4)
    return x / np.sqrt((x ** 2).sum(1, keepdims=True))


R = {f.stem: np.fft.rfft(norm(np.load(f).astype(float)), N).astype(np.complex64)
     for d in ("raw50", "raw50_sub02", "raw50_sub06") for f in sorted((SCRATCH / d).glob("*.npy"))}
print("raw recordings", len(R))


def match(name, x):
    P = np.fft.rfft(norm(resample_poly(x - np.median(x, 1, keepdims=True), 1, 20, axis=1)), N)
    res = []
    for r, Q in R.items():
        c = np.fft.irfft((Q * np.conj(P)).sum(0), N) / 64
        k = int(c.argmax())
        res.append((c[k], r, (k if k < N // 2 else k - N) / FS))
    res.sort(reverse=True)
    print(f"{name}: " + " | ".join(f"{r} r {v:.3f} start {s:+.2f} s" for v, r, s in res[:3]), flush=True)


seg = lambda A, i: np.asarray(A[i * SEG_PER_EP:(i + 1) * SEG_PER_EP]).transpose(1, 0, 2).reshape(64, -1).astype(np.float64)
match("control, released sub-0001 S09E03", seg(old, 12))
for i in range(10):
    match(f"released sub-0002 {EPISODES[10 + i]}", seg(rel, i))

print("== 3. other released files, same segment number: median correlation over 40 segments and share of equal segments")
from pathlib import Path

other = {"sub-0001": old, "sub-0005": np.load(Path.home() / "dreams/cinesync/data/eeg_sub0005.npy", mmap_mode="r")}
rng = np.random.default_rng(0)
for name, A in other.items():
    r, eq = [], 0
    for i in np.sort(rng.choice(len(rel), 40, False)):
        x, y = np.asarray(rel[i]).astype(float), np.asarray(A[13500 + i]).astype(float)
        eq += np.allclose(x, y, rtol=1e-3) or np.allclose(x, y * 1e6, rtol=1e-3)
        r.append(np.corrcoef(x[:60].ravel(), y[:60].ravel())[0, 1])
    print(name, A.shape, "median r", round(float(np.median(r)), 3), "equal", eq, "/ 40")
q = [seg(rel, i) for i in (0, 5)]
print("released sub-0002: channel sd uV", [np.round(np.percentile(v.std(1), [0, 25, 50, 75, 100]), 1).tolist() for v in q])
