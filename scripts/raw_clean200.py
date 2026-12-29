"""Raw season 9 EEG (training episodes) to 200 Hz, cleaned more carefully than raw_clean.py, for the shot-cut analysis.

Steps: scanner artefact by average subtraction (31 volumes), low-pass 40 Hz, heartbeat artefact by an optimal basis set (mean + 3
components per channel, locked to the R peak), noisy channels interpolated, average reference over the 60 scalp channels.
Time zero = first TREV. Nothing here looks at the videos. Prints noise figures and the gain on an artificial response that is
added to the raw signal before cleaning. Participant codes are not printed.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mne
import numpy as np
from scipy.signal import butter, find_peaks, resample_poly, sosfiltfilt, welch

from common import SCRATCH
from raw_markers import trev_times

DATA = Path("/srv/projects/DREAMS/data")
ROOT = {"sub01": DATA / "CineBrain_EEG_raw/extracted/sub01", "sub02": DATA / "CineBrain_EEG_raw_sub02/extracted/sub02"}
OUT = SCRATCH / "raw200"
TR, HALF, N_TR, FS = 800, 15, 1350, 200
OCC = [33, 35, 36, 37, 38, 39]  # E numbers: the six most posterior electrodes of the net (y < -70 mm)
SCALP = np.arange(60)


def template_subtract(x):
    """x: channel x sample at 1000 Hz, a whole number of volumes."""
    n = x.shape[1] // TR
    v = x.reshape(len(x), n, TR)
    v = v - np.median(v, axis=2, keepdims=True)
    c = np.cumsum(np.concatenate([np.zeros((len(x), 1, TR)), v], 1), 1)
    lo, hi = np.maximum(np.arange(n) - HALF, 0), np.minimum(np.arange(n) + HALF + 1, n)
    return x - ((c[:, hi] - c[:, lo]) / (hi - lo)[None, :, None]).reshape(len(x), -1)


def down(x):
    y = resample_poly(sosfiltfilt(butter(4, 40, fs=1000, output="sos"), x, axis=1), 1, 5, axis=1)
    return sosfiltfilt(butter(2, 0.5, "high", fs=FS, output="sos"), y, axis=1)


def r_peaks(ecg):
    """ecg at 200 Hz, scanner artefact removed. Two passes: large deflections, then correlation with their average."""
    e = sosfiltfilt(butter(3, [5, 25], "band", fs=FS, output="sos"), ecg)
    e = np.clip(e / (1.4826 * np.median(np.abs(e))), -15, 15)
    p, _ = find_peaks(np.abs(e), distance=round(0.5 * FS), height=2.5)
    p = p[(p > 30) & (p < len(e) - 30)]
    seg = np.stack([e[i - 20:i + 21] for i in p])
    ref = seg[np.sign(seg[:, 20]) == np.sign(np.median(seg[:, 20]))].mean(0)
    c = np.correlate(e, ref - ref.mean(), "same") / (np.linalg.norm(ref) * len(ref) ** 0.5)
    p, _ = find_peaks(c, distance=round(0.55 * FS), height=0.3 * np.percentile(c[p], 75))
    return p


def heartbeat_subtract(x, p, n_pc=3):
    rr = int(np.median(np.diff(p)))
    a, b = -round(0.1 * FS), rr - round(0.1 * FS)
    p = p[(p + a >= 0) & (p + b <= x.shape[1])]
    idx = p[:, None] + np.arange(a, b)
    y = x.copy()
    for ch in range(len(x)):
        E = x[ch, idx]
        E = E - E.mean(1, keepdims=True)
        size = E.std(1)
        good = E[size < 3 * np.median(size)]
        m = good.mean(0)
        _, _, v = np.linalg.svd(good - m, full_matrices=False)
        B = np.linalg.qr(np.vstack([m, v[:n_pc]]).T)[0]
        # beats closer than the median interval overlap: subtract each sample once, from the later beat
        fit = np.zeros(x.shape[1])
        fit[idx] = E @ B @ B.T
        y[ch] -= fit
    return y


def interpolate(x, info, bad):
    raw = mne.io.RawArray(x * 1e-6, info.copy(), verbose="error")
    raw.info["bads"] = [raw.ch_names[i] for i in bad]
    return raw.interpolate_bads(reset_bads=True, verbose="error").get_data() * 1e6


def rereference(x):
    return x - x[SCALP].mean(0)


def noisy_channels(x):
    b = sosfiltfilt(butter(4, [1, 20], "band", fs=FS, output="sos"), x, axis=1)
    s = np.log(1.4826 * np.median(np.abs(b - np.median(b[SCALP], 0)), 1) + 1e-6)
    m = np.median(s[SCALP])
    mad = 1.4826 * np.median(np.abs(s[SCALP] - m))
    return [int(i) for i in SCALP if abs(s[i] - m) > 3.5 * mad]


def process(x, ecg, info, p=None, bad=None):
    y, e = down(template_subtract(x)), down(template_subtract(ecg))[0]
    p = r_peaks(e) if p is None else p
    z = heartbeat_subtract(y, p)
    bad = noisy_channels(z) if bad is None else bad
    fix = lambda v: rereference(interpolate(v, info, bad) if bad else v)
    return fix(y), fix(z), p, bad


def locked_share(x, idx):
    """Share of the 1-20 Hz variance explained by the average over events, corrected for the number of events."""
    E = x[:, idx]
    n = E.shape[1]
    E = E - E.mean(2, keepdims=True)
    return (E.mean(1).var(1) - E.var(1).mean(1) / n) / E.var((1, 2))


def run(job):
    subj, ep = job
    d = ROOT[subj] / f"{subj}_{900 + ep:04d}.mff"
    raw = mne.io.read_raw_egi(d, preload=True, verbose="error")
    assert raw.info["sfreq"] == 1000
    first = round(trev_times(d)[0] * 1000)
    n = min(N_TR, (raw.n_times - first) // TR) * TR
    x, ecg = raw.get_data(picks="eeg")[:64, first:first + n] * 1e6, raw.get_data(picks="ecg")[:, first:first + n] * 1e6
    info = mne.pick_info(raw.info, range(64))
    aas, obs, p, bad = process(x, ecg, info)
    np.savez(OUT / f"{subj}_{ep}.npz", aas=aas.astype(np.float32), obs=obs.astype(np.float32), r=p, bad=bad)

    # artificial response at 300 random times, only at the occipital electrodes, 20 uV: how much survives the cleaning?
    rng = np.random.default_rng(ep)
    t = np.arange(-100, 500) / 1000
    w = np.exp(-0.5 * ((t - 0.11) / 0.02) ** 2) - 0.8 * np.exp(-0.5 * ((t - 0.18) / 0.03) ** 2)
    ev, occ = np.sort(rng.choice(np.arange(2000, n - 2000), 300, replace=False)), np.array(OCC) - 1
    s = np.zeros(n)
    s[ev] = 1
    add = np.zeros_like(x)
    add[occ] = 20 * np.convolve(s, w)[100: 100 + n]
    _, with_it, _, _ = process(x + add, ecg, info, p, bad)
    ideal, got = rereference(down(add))[occ], (with_it - obs)[occ]
    gain = [(a @ b) / (a @ a) for a, b in zip(ideal, got)]

    bp = butter(4, [1, 20], "band", fs=FS, output="sos")
    out = {"subj": subj, "ep": ep, "bad": [i + 1 for i in bad], "bpm": round(60 * FS / float(np.median(np.diff(p))), 1),
           "rr_irregular": round(float((np.abs(np.diff(p) / np.median(np.diff(p)) - 1) > 0.3).mean()), 3), "gain": round(float(np.mean(gain)), 3)}
    rr = int(np.median(np.diff(p)))
    q = p[p + rr < obs.shape[1]]
    beat, vol = q[:, None] + np.arange(rr), np.arange(0, obs.shape[1] // 160 * 160, 160)[:, None] + np.arange(160)
    rest = np.setdiff1d(SCALP, occ)
    for name, y in (("aas", aas), ("obs", obs)):
        y = sosfiltfilt(bp, y, axis=1)
        sd = 1.4826 * np.median(np.abs(y), 1)
        f, P = welch(y, FS, nperseg=FS * 16)  # 1/16 Hz bins: harmonics of 1.25 Hz fall on bins
        h = np.array([1.25 * k for k in range(1, 17)])
        b = np.round(h * 16).astype(int)
        ratio = P[:, b].sum(1) / (sum(P[:, b + j] for j in (-6, -5, -4, 4, 5, 6)).sum(1) / 6)
        bl, vl = locked_share(y, beat), locked_share(y, vol)
        out[name] = {k: [round(float(np.median(v[occ])), 3), round(float(np.median(v[rest])), 3)] for k, v in
                     (("sd_uv", sd), ("mr_harmonic_ratio", ratio), ("volume_locked", vl), ("beat_locked", bl))}
    return out


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    jobs = [(s, e) for s in ROOT for e in range(1, 9)]
    if len(sys.argv) > 1:
        jobs = jobs[:1]
    res = []
    with ProcessPoolExecutor(4) as pool:
        for r in pool.map(run, jobs):
            res.append(r)
            print(json.dumps(r), flush=True)
    json.dump(res, open(OUT / "quality.json", "w"), indent=1)
