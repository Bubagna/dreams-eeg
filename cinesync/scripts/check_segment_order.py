"""Which later segment continues segment i? Border jump (64 channels) to segment i+d, divided by the normal step inside the segments."""
import numpy as np
from pathlib import Path
R = Path.home() / "dreams/cinesync/data"
for s in ("0001", "0005"):
    E = np.load(R / f"eeg_sub{s}.npy", mmap_mode="r")
    for run in (0, 12, 18, 19):
        x = np.asarray(E[run * 1350:(run + 1) * 1350]); a, z = x[:, :, 0].copy(), x[:, :, -1].copy()
        step = np.median(np.abs(np.diff(x[::10], axis=2))); n = len(x) - 6
        J = np.stack([np.median(np.abs(a[d:n + d] - z[:n]), axis=1) for d in range(1, 7)], 1) / step
        best = J.argmin(1) + 1; ok = J.min(1) < 3
        print(s, "run", run, "median jump to i+1..i+6", np.round(np.median(J, 0), 1), "| continuous partner found", round(ok.mean(), 2), "of which at i+1..i+6", np.bincount(best[ok], minlength=7)[1:])
