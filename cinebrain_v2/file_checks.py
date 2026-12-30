"""Checks of the new files that do not use the pairing of EEG and films, and comparison with the old files."""
import csv
import json

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

from paths import DATA, EPISODES, OLD, RUNS

old = np.load(OLD / "eeg_1000hz_uv.npy", mmap_mode="r")
sos = butter(2, [1, 40], "band", fs=250, output="sos")
out = {"runs": []}


def read_csv(p):
    r = list(csv.DictReader(open(p, encoding="utf-8-sig", errors="replace")))[0]
    return float(r["videoStartTime"]), float(r["videoStopTime"])


def prep(x):
    """1000 Hz microvolt to 250 Hz, 1-40 Hz, median reference, unit norm per channel."""
    x = sosfiltfilt(sos, resample_poly(x - np.median(x, 1, keepdims=True), 1, 4, axis=1), axis=1)
    x = x - np.median(x, 0)
    s = 1.4826 * np.median(np.abs(x), 1, keepdims=True) + 1e-9
    return np.clip(x / s, -4, 4), s[:, 0]


def lag_of(piece, whole):
    """Position in `whole` where `piece` fits best, with the mean normalised correlation over channels."""
    N = 2 ** int(np.ceil(np.log2(whole.shape[1] + piece.shape[1])))
    c = np.fft.irfft((np.fft.rfft(whole, N) * np.conj(np.fft.rfft(piece, N))), N)[:, : whole.shape[1] - piece.shape[1] + 1]
    q = np.cumsum(np.c_[np.zeros(len(whole)), whole ** 2], 1)
    e = q[:, piece.shape[1]:] - q[:, : -piece.shape[1]]
    r = (c / np.sqrt(e * (piece ** 2).sum(1, keepdims=True) + 1e-9)).mean(0)
    k = int(r.argmax())
    return k, float(r[k])


for i in range(20):
    a = np.load(DATA / f"processed/EEG/sub-0001/run-{i + 1:02d}.npy", mmap_mode="r")
    x = np.asarray(a)
    d = {"run": i + 1, "episode": EPISODES[i], "shape": list(x.shape), "dtype": str(x.dtype), "nan": int(np.isnan(x).sum())}
    c = x.transpose(1, 0, 2).reshape(64, -1).astype(np.float64) * 1e6
    sd = c.std(1)
    d["median_sd_uv"], d["flat"] = float(np.median(sd)), int((sd < 1e-3).sum())
    d["windows_over_150uv"] = float((np.abs(x).max((1, 2)) > 150e-6).mean())
    # continuity
    f, l, l2 = x[:, :60, 0], x[:, :60, -1], x[:, :60, -2]
    inner = np.median(np.abs(np.diff(x[:, :60, 400:481], axis=-1)), (1, 2))
    d["border_jump_over_step"] = float(np.median(np.median(np.abs(f[1:] - l[:-1]), 1) / inner[:-1]))
    pred = 2 * l - l2
    best = np.array([np.median(np.abs(f - p), 1).argmin() for p in pred[:-1]])
    step = best - np.arange(len(x) - 1)
    v, n = np.unique(step, return_counts=True)
    d["next_is_best_successor"] = float((step == 1).mean())
    d["top_successor_steps"] = {int(v[j]): int(n[j]) for j in np.argsort(-n)[:3]}
    d["repeated_windows"] = int(len(x) - len(np.unique(x[:, 0, :50], axis=0)))
    # old against new
    o = old[i * 1350:(i + 1) * 1350].transpose(1, 0, 2).reshape(64, -1).astype(np.float64)
    (n25, sn), (o25, so) = prep(c), prep(o)
    d["amplitude_new_over_old"] = float(np.median(sn / (so + 1e-9)))
    for name, start in (("begin", 5), ("middle", 510), ("end", 1010)):
        k, r = lag_of(n25[:, start * 250:(start + 60) * 250], o25)
        d[f"offset_{name}_s"], d[f"r_{name}"] = k / 250 - start, r
    d["csv_new"] = read_csv(DATA / f"rawdata/behavior/sub-0001/run-{i + 1:02d}.csv")
    d["csv_old"] = read_csv(OLD / f"sub01_beh/sub01_{i + 1}.csv")
    out["runs"].append(d)
    print(json.dumps(d), flush=True)

new_env = np.load(RUNS / "audio_env_new_50hz.npy")[:, 6].reshape(30, -1).astype(float)
old_env = np.load(OLD / "audio_env_50hz.npy").reshape(30, -1).astype(float)
z = lambda v: (v - v.mean(-1, keepdims=True)) / v.std(-1, keepdims=True)
A, B = np.fft.rfft(z(new_env)), np.fft.rfft(z(old_env))
out["audio"] = []
print("audio: new envelope against old. lag > 0: a sound comes later in the new files")
for e in range(30):
    c = np.fft.irfft(A[e] * np.conj(B), n=54000) / 54000
    v, k = np.unravel_index(c.argmax(), c.shape)
    k = k if k < 27000 else k - 54000
    d = {"episode": EPISODES[e], "r_lag0": float(c[e, 0]), "best_old_episode": EPISODES[v], "best_r": float(c.max()), "lag_s": k / 50}
    parts = []
    for b in range(6):
        s = slice(b * 9000, (b + 1) * 9000)
        q = np.fft.irfft(np.fft.rfft(z(new_env[e, s])) * np.conj(np.fft.rfft(z(old_env[v, s]))), n=9000) / 9000
        j = int(q.argmax())
        parts.append(((j if j < 4500 else j - 9000) / 50, round(float(q.max()), 2)))
    d["blocks_180s_lag_r"] = parts
    out["audio"].append(d)
    print(json.dumps(d), flush=True)
json.dump(out, open(RUNS / "file_checks.json", "w"), indent=1)
