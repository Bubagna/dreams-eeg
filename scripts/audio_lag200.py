"""When does the film start in each recording? Lag of the audio envelope in the EEG, per episode, with the new cleaning.

Preparation for the shot-cut analysis, does not use the cuts. The decoder is fitted on the other episodes of the same subject.
Also shows whether the heartbeat cleaning helps, on a response that is known to exist.
"""
import csv
import json

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

from common import CLIPS_PER_EP, SCRATCH

FS, LAGS, ALPHA = 50, np.arange(26), 0.1
T = CLIPS_PER_EP * 4 * FS
bp = butter(2, [0.5, 8], "band", fs=FS, output="sos")
z = lambda x: (x - x.mean(-1, keepdims=True)) / (x.std(-1, keepdims=True) + 1e-9)
env = np.load(SCRATCH / "audio_env_50hz.npy").reshape(30, T).astype(float)[10:18]
Y = z(sosfiltfilt(bp, env, axis=1))
EP = range(1, 9)


def nominal(subj):
    out = {}
    for e in EP:
        with open(SCRATCH / f"{subj}_beh/{subj}_{e + 10}.csv", encoding="utf-8", errors="replace") as f:
            out[e] = float(next(csv.DictReader(f))["videoStartTime"])
    return out


def load(subj, e, kind):
    x = resample_poly(np.load(SCRATCH / f"raw200/{subj}_{e}.npz")[kind].astype(float), 1, 4, axis=1)
    x = sosfiltfilt(bp, x, axis=1)
    x = z(np.clip(x / (1.4826 * np.median(np.abs(x), 1, keepdims=True)), -4, 4))
    return np.pad(x, ((0, 0), (0, max(0, T - x.shape[1]))))[:, :T]


if __name__ == "__main__":
    out = {}
    for subj in ("sub01", "sub02"):
        nom = nominal(subj)
        start = {e: nom[e] if abs(nom[e] - 1.8) < 0.5 else 1.8 for e in EP}  # sub02 S09E02 has an impossible value
        for kind in ("aas", "obs"):
            X = {e: load(subj, e, kind) for e in EP}
            C = {e: (L := np.concatenate([np.roll(X[e], -k, 1) for k in LAGS])) @ L.T / T for e in EP}
            fx = {e: np.fft.rfft(X[e]) for e in EP}
            xc = {e: np.fft.irfft(fx[e] * np.conj(np.fft.rfft(Y[e - 1])), n=T) / T for e in EP}
            lag, k = dict(start), np.arange(-15 * FS, 15 * FS + 1)
            for it in range(4):
                b = {e: xc[e][:, (round(lag[e] * FS) + LAGS) % T].T.ravel() for e in EP}
                new, zs, halves = {}, {}, {}
                for e in EP:
                    A = np.mean([C[f] for f in EP if f != e], 0)
                    w = np.linalg.solve(A + ALPHA * np.trace(A) / len(A) * np.eye(len(A)), np.mean([b[f] for f in EP if f != e], 0))
                    p = w @ np.concatenate([np.roll(X[e], -j, 1) for j in LAGS])
                    cc = lambda q, y: np.fft.irfft(np.fft.rfft(q) * np.conj(np.fft.rfft(y)), n=T) / T
                    c = cc(p, Y[e - 1])
                    near = np.abs(k / FS - start[e]) <= 0.6
                    v = c[k % T] / c.std()
                    zs[e], new[e] = v[near].max(), k[near][v[near].argmax()] / FS
                    m = np.arange(T) < T // 2
                    halves[e] = [k[near][cc(p * s, Y[e - 1])[k % T][near].argmax()] / FS for s in (m, ~m)]
                lag = new
            print(subj, kind, "z", {e: round(float(v), 1) for e, v in zs.items()}, "mean z", round(float(np.mean(list(zs.values()))), 2))
            print("   lag", lag, "halves", halves)
            print("   lag - videoStartTime", {e: round(lag[e] - nom[e], 2) for e in EP}, "sd", round(float(np.std([lag[e] - start[e] for e in EP])), 3), flush=True)
        shift = np.mean([start[e] - lag[e] for e in EP])  # the common part (brain delay) cannot be separated from the start
        out[subj] = {"start_from_file": start, "start_from_audio": {e: round(float(lag[e] + shift), 3) for e in EP}, "z": {e: float(zs[e]) for e in EP}}
    json.dump(out, open(SCRATCH / "raw200/start_times.json", "w"), indent=1)
