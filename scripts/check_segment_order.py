"""Are the 0.8 s segments of the released EEG files consecutive in time? Read-only, no videos. Reference: sub-0001.

Out of order segments and a filter or normalisation applied piece by piece both give jumps at the borders. They are told apart so:
A. jump at the border over the step between neighbouring samples inside a segment;
B. slope (last 10 ms of segment i, first 10 ms of segment i+1), correlation over the 60 scalp channels: an offset or a common gain per piece
   does not change it, a wrong order destroys it;
C. where is the true successor? The first sample of every segment of the file is compared with the last sample of segment i, extrapolated by one
   step. If the pieces are only out of order, a successor as close as an ordinary step exists somewhere else in the file.
"""
from pathlib import Path

import numpy as np

h = Path.home() / "dreams"
FILES = {"sub-0001": h / "scratch/eeg_1000hz_uv.npy", "sub-0002 (season 9 only)": h / "scratch/eeg_1000hz_uv_sub02_s9.npy", "sub-0005": h / "cinesync/data/eeg_sub0005.npy"}
for name, f in FILES.items():
    A = np.load(f, mmap_mode="r")
    n = len(A)
    ends = np.empty((n, 60, 24), np.float32)
    inner = np.empty(n)
    for a in range(0, n, 500):
        v = np.asarray(A[a:a + 500, :60])
        ends[a:a + 500] = np.concatenate([v[..., :12], v[..., -12:]], -1)
        inner[a:a + 500] = np.median(np.abs(v[..., 401:480] - v[..., 400:479]), (1, 2))
    first, last = ends[..., 0], ends[..., -1]
    jump = np.median(np.abs(first[1:] - last[:-1]), 1) / inner[:-1]
    s1, s0 = ends[1:, :, 10] - ends[1:, :, 0], ends[:-1, :, 23] - ends[:-1, :, 13]
    zs = lambda x: (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-9)
    slope = (zs(s1) * zs(s0)).mean(1)
    pred = last + (last - ends[..., -2])
    succ, dist, own = np.empty(n - 1, int), np.empty(n - 1), np.empty(n - 1, int)
    for i in range(n - 1):
        d = np.median(np.abs(first[:, ::3] - pred[i, ::3]), 1)
        succ[i], dist[i], own[i] = d.argmin(), d.min(), (d < d[i + 1]).sum() + 1
    ratio, step = dist / inner[:-1], succ - np.arange(n - 1)
    inside = np.arange(1, n) % 1350 != 0
    ep = np.arange(n - 1) // 1350
    print(f"== {name}: {n} segments")
    print("  A border jump / inside step, median", round(float(np.median(jump[inside])), 1), "per episode", [round(float(np.median(jump[inside & (ep == e)])), 1) for e in range(n // 1350)])
    print("  B slope correlation across the border, median", round(float(np.median(slope[inside])), 2), "per episode", [round(float(np.median(slope[inside & (ep == e)])), 2) for e in range(n // 1350)])
    print("  C next segment in the file is the closest of all: share", round(float((own[inside] == 1).mean()), 3), "per episode", [round(float((own[inside & (ep == e)] == 1).mean()), 2) for e in range(n // 1350)])
    good = inside & (ratio < 3)
    v, c = np.unique(step[good], return_counts=True)
    o = np.argsort(-c)[:8]
    print("  C distance of the closest start / inside step, quartiles", np.round(np.percentile(ratio[inside], [25, 50, 75]), 1).tolist(), "| share with a successor within 3 steps", round(float(good.sum() / inside.sum()), 3),
          "| most frequent (successor - i): count", dict(zip(v[o].tolist(), c[o].tolist())), flush=True)
