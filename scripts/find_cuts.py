# WARNING (30 Dec 2026): the times of the cuts found here are wrong, by up to 10 s at the end of an episode. Video clip i starts at i * 95 * 1001 / 24000 s of film (3.9623 s per clip) and not at 4 * i s. See docs/01-cinebrain-data-check.md.
"""Shot cuts of S09E01-08 from the 8 fps frames, with a contact sheet to check them by eye. No EEG.

A cut is a jump between two frames that is large, larger than the changes around it, and leaves two pictures that do not resemble
each other. The real cut lies somewhere in the 125 ms before the first new frame; the stored time is the middle of that interval.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import CLIPS_PER_EP, SCRATCH

g = np.load(SCRATCH / "gray_frames.npy", mmap_mode="r")
print("frames", g.shape)
times, info, strips = {}, [], []
rng = np.random.default_rng(0)
for ep in range(1, 9):
    e = 9 + ep
    f = g[e * CLIPS_PER_EP:(e + 1) * CLIPS_PER_EP, :32].reshape(CLIPS_PER_EP * 32, -1).astype(np.float32)
    z = (f - f.mean(1, keepdims=True)) / (f.std(1, keepdims=True) + 1)
    d, r = np.abs(np.diff(f, axis=0)).mean(1), (z[1:] * z[:-1]).mean(1)
    around = np.stack([np.roll(d, k) for k in (-3, -2, 2, 3)]).max(0)
    around1 = np.stack([np.roll(d, k) for k in (-1, 1)]).min(0)
    cut = np.flatnonzero((d > 12) & (r < 0.75) & (d > 2 * np.median(np.stack([np.roll(d, k) for k in (-4, -3, -2, 2, 3, 4)]), 0)) & (d > 1.5 * around1)) + 1
    keep = np.concatenate([[True], np.diff(cut) > 2])  # two jumps within 250 ms: keep the first
    cut = cut[keep]
    times[f"ep{ep}"] = cut / 8 - 0.0625
    lum = f[cut + 0].mean(1) - f[cut - 1].mean(1)
    times[f"lum{ep}"], times[f"size{ep}"] = lum, d[cut - 1]
    miss = np.setdiff1d(np.flatnonzero((d > 12) & (r < 0.85)) + 1, np.concatenate([cut, cut + 1, cut - 1]))
    print(f"S09E{ep:02d}: {len(cut)} cuts, median gap {np.median(np.diff(cut)) / 8:.2f} s, {np.mean(np.diff(cut) < 8):.2f} closer than 1 s, near misses {len(miss)}, share of cuts at a clip border {np.mean(cut % 32 == 0):.3f} (chance 0.031)")
    for name, pool in (("cut", cut), ("near miss", miss)):
        for i in rng.choice(pool, min(3 if name == "cut" else 1, len(pool)), replace=False):
            strips.append((f"{name} E{ep}", np.concatenate([f[j].reshape(g.shape[2], -1) for j in range(i - 2, i + 2)], 1)))
np.savez(SCRATCH / "cuts_s9.npz", **times)
fig, ax = plt.subplots(8, 4, figsize=(20, 15))
for a, (t, s) in zip(ax.ravel(), strips):
    a.imshow(s, cmap="gray", vmin=0, vmax=255), a.set_title(t, fontsize=9), a.axis("off")
plt.tight_layout(), plt.savefig(SCRATCH / "cuts_check.png", dpi=60)
