"""Feature sets shared by the cross-validation and the final test."""
import json

import numpy as np

from emd import N_TRAIN, ROOT, Space, average, binned, load, zscored

WINDOWS = {"0-1.0": (0, 100), "0-3.5": (0, 348)}  # samples at 100 Hz; 348 is a multiple of both bin sizes
TARGETS = ("semantic", "human", "frame", "mpnet", "motion")


def targets():
    out = {k: np.load(ROOT / f"targets/{k}.npy").astype(np.float64) for k in TARGETS[:4]}
    m = np.load(ROOT / "targets/motion.npy").astype(np.float64)
    out["motion"] = (m - m[:N_TRAIN].mean(0)) / (m[:N_TRAIN].std(0) + 1e-9)
    return out


class EEG:
    """Trial features of one subject, cached per whitening and channel set."""

    def __init__(self, sub):
        self.eeg, self.t = load(sub)
        self.row = self.t.row.to_numpy()
        self.names = json.load(open(ROOT / f"sub-{sub:02}/info.json"))["eeg"]["ch_names"]
        self.cache = {}

    def z(self, whiten, channels=None):
        key = (whiten, tuple(channels) if channels is not None else None)
        if key not in self.cache:
            self.cache = {key: zscored(self.eeg, self.t, whiten, channels)}
        return self.cache[key]

    def trials(self, whiten, start, stop, step, channels=None):
        return binned(self.z(whiten, channels), start, stop, step)


class Eye:
    """Gaze x, gaze y, pupil and the fraction of missing samples (blinks), scaled per session like the EEG. 50 Hz."""

    def __init__(self, sub):
        import pandas as pd
        d = ROOT / f"sub-{sub:02}"
        self.t = pd.read_csv(d / "eye_trials.csv")
        self.row = self.t.video.to_numpy() - 1
        x = np.load(d / "eye.npy").astype(np.float64)
        x = np.concatenate([x, np.isnan(x[:, :1]).astype(np.float64)], 1)
        for s in range(1, 9):
            i = np.flatnonzero(self.t.session == s)
            tr = i[self.row[i] < N_TRAIN]
            med = np.nanmedian(x[tr][:, :3], (0, 2), keepdims=True)
            sd = 1.4826 * np.nanmedian(np.abs(x[tr][:, :3] - med), (0, 2), keepdims=True)
            x[i[0]:i[-1] + 1, :3] = np.clip((x[i][:, :3] - med) / sd, -10, 10)  # gross outliers first
            x[i[0]:i[-1] + 1, :3] -= np.nanmean(x[tr][:, :3], 0)
        self.x = x / np.nanstd(x[self.row < N_TRAIN], (0, 2), keepdims=True)

    def trials(self, start, stop, step):
        """Same arguments as the EEG at 100 Hz; missing samples are left out of a bin and an empty bin is zero."""
        a, st = 5 + start // 2, step // 2
        n = (stop - start) // step
        y = self.x[:, :, a:a + n * st].reshape(len(self.x), 4, n, st)
        k = np.isfinite(y).sum(-1)
        return (np.nansum(y, -1) / np.maximum(k, 1)).reshape(len(y), -1)


def spaces(Y, dims, powers):
    for d in dims:
        for p in powers:
            yield d, p, Space(Y, d, p)


def video_mean(x, row):
    return average(x, row, N_TRAIN + 102)[0]
