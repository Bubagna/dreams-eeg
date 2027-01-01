"""EEG of the allowed episodes, cleaned as for the encoder (clean_episode), 100 Hz, cut at the start of the film.

Sources: "new1" = subject 1, corrected files of 23 December; "sub01", "sub02", "sub06" = raw EEG cleaned by raw_clean200.py (scanner and heartbeat).
Season 7: EEG late by the shift found with the sound, so the cut is moved by that shift. Pictures are never read here.
"""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.signal import resample_poly

from base import CACHE, DATA, NEW, PERSONS, S7_SHIFT, S9, SCRATCH, number, save, start_time
from retrieval_data import clean_episode


def published(ep):
    x = np.load(NEW / f"processed/EEG/sub-0001/run-{number(ep) + 1:02d}.npy").transpose(1, 0, 2).reshape(64, -1).astype(np.float64) * 1e6
    return resample_poly(x - np.median(x, 1, keepdims=True), 1, 5, axis=1)


def season7_raw(person, ep):
    import mne
    import raw_clean200 as rc
    from raw_markers import trev_times
    d = rc.ROOT[person] / f"{person}_07{ep[4:6]}.mff"
    r = mne.io.read_raw_egi(d, preload=True, verbose="error")
    assert r.info["sfreq"] == 1000
    first = round(trev_times(d)[0] * 1000)
    n = min(rc.N_TR, (r.n_times - first) // rc.TR) * rc.TR
    x, ecg = r.get_data(picks="eeg")[:64, first:first + n] * 1e6, r.get_data(picks="ecg")[:, first:first + n] * 1e6
    return rc.process(x, ecg, mne.pick_info(r.info, range(64)))[1]


def run(job):
    source, ep = job
    out = CACHE / f"{source}_{ep}.npy"
    if out.exists():
        return source, ep, "exists"
    shift = S7_SHIFT.get(ep, 0.0)
    if source == "new1":
        x, t0 = published(ep), shift
    else:
        x = np.load(SCRATCH / f"raw200/{source}_{int(ep[4:6])}.npz")["obs"].astype(np.float64) if ep in S9 else season7_raw(source, ep)
        t0 = start_time(source, ep) + shift
    x = x[:, round(200 * t0):]
    y = clean_episode(x, 0.5, 40.0, whiten=0.1)
    assert np.isfinite(y).all()
    np.save(out, y)
    return source, ep, round(t0, 4), list(y.shape), round(float(y.std()), 3), float((np.abs(y).max(0) == 0).mean())


if __name__ == "__main__":
    CACHE.mkdir(parents=True, exist_ok=True)
    jobs = [(s, e) for s in ("new1", *PERSONS) for e in S9] + [(s, e) for s in ("new1", "sub01", "sub02") for e in S7_SHIFT]
    res = []
    with ProcessPoolExecutor(4) as pool:
        for r in pool.map(run, jobs):
            print(r, flush=True)
            res.append(r)
    save("prepare.json", res)
