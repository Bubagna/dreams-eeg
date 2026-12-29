"""Raw EGI recordings to 50 Hz, with the scanner artefact removed by average artefact subtraction. Time zero = first TREV."""
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mne
import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

from common import SCRATCH
from raw_markers import trev_times

TR, HALF = 800, 15
SUBJ = os.environ.get("SUBJ", "sub01")
OUT = SCRATCH / ("raw50" if SUBJ == "sub01" else f"raw50_{SUBJ}")


def clean(d):
    raw = mne.io.read_raw_egi(d, preload=True, verbose="error")
    fs = raw.info["sfreq"]
    trev = trev_times(d)
    x = raw.get_data(picks="eeg")[:64] * 1e6
    s = np.round(trev * fs).astype(int)
    if fs != 1000 or len(s) < 1000:
        return f"{d.name}: fs {fs}, {len(s)} TREV: skipped"
    first = s[0]
    # expected volume starts on a regular grid, so that missing or extra markers do not matter
    n = min(1350, (x.shape[1] - first) // TR)
    drift = np.abs((s - first + TR // 2) % TR - TR // 2).max()
    x = x[:, first: first + n * TR].reshape(64, n, TR)
    before = x.std((1, 2))
    x = x - np.median(x, axis=2, keepdims=True)
    c = np.cumsum(np.concatenate([np.zeros((64, 1, TR)), x], 1), 1)
    lo, hi = np.maximum(np.arange(n) - HALF, 0), np.minimum(np.arange(n) + HALF + 1, n)
    tpl = (c[:, hi] - c[:, lo]) / (hi - lo)[None, :, None]
    ratio = tpl.std((1, 2)) / before
    y = (raw.get_data(picks="eeg")[:64, first: first + n * TR] * 1e6 - tpl.reshape(64, -1))
    y = resample_poly(y - np.median(y, 1, keepdims=True), 1, 20, axis=1)
    y = sosfiltfilt(butter(2, 0.2, "high", fs=50, output="sos"), y, axis=1).astype(np.float32)
    np.save(OUT / (d.stem + ".npy"), y)
    return f"{d.name}: {n} TRs, max marker deviation from the 0.8 s grid {drift} samples, raw sd {np.median(before):.0f} uV, template share {np.median(ratio):.2f}, clean sd {np.median(y.std(1)):.1f} uV"


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(4) as pool:
        for line in pool.map(clean, sorted(Path(sys.argv[1]).glob(f"{SUBJ}_*.mff"))):
            print(line, flush=True)
