# WARNING (30 Dec 2026): the times of the cuts used here are wrong. Video clip i starts at i * 95 * 1001 / 24000 s of film (3.9623 s per clip) and not at 4 * i s. See docs/01-cinebrain-data-check.md.
"""Average EEG response to shot cuts (training episodes), against the same average taken at circularly shifted times."""
import numpy as np

from common import CLIPS_PER_EP, SCRATCH
from retrieval_data import N_CLIP, TRAIN_EP, load_eeg

g = np.load(SCRATCH / "gray_frames.npy", mmap_mode="r").reshape(30, CLIPS_PER_EP, 33, -1)
eeg = load_eeg(TRAIN_EP, low=0.5, high=30)
n = eeg.shape[-1]
avg, count = 0, 0
for e, x in zip(TRAIN_EP, eeg):
    f = g[e - 1, :N_CLIP, :32].reshape(N_CLIP * 32, -1).astype(np.float32)
    d = np.abs(np.diff(f, axis=0)).mean(1)
    cut = np.flatnonzero((d > 25) & (d > 3 * np.median(d))) + 1
    s = np.zeros(n)
    s[np.round(cut / 8 * 100).astype(int)] = 1
    count += len(cut)
    avg = avg + np.fft.irfft(np.conj(np.fft.rfft(s)) * np.fft.rfft(x), n=n)
avg /= count
win = np.lib.stride_tricks.sliding_window_view(np.concatenate([avg, avg[:, :60]], 1), 60, axis=1)[:, :n]
base = win - win[..., :5].mean(-1, keepdims=True)
power = (base ** 2).mean((0, 2))  # global power of the 0-0.6 s response, for every circular shift
far = np.concatenate([power[500:-500]])
print("cuts", count, "power at 0:", power[0], "null", far.mean(), far.std(), "z", (power[0] - far.mean()) / far.std(), "p", (far >= power[0]).mean())
for s in range(-300, 301, 20):
    print(f"{s / 100:+.1f}s z {(power[s] - far.mean()) / far.std():.1f}", end="  ")
gfp, null = avg.std(0), avg.std(0)[1000:-1000]
print("\nfield strength z per 50 ms from -0.2 s:", [round(float((gfp[k] - null.mean()) / null.std()), 1) for k in range(-20, 80, 5)])
