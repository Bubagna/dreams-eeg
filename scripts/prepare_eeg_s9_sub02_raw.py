# WARNING (30 Dec 2026): the clip numbers written here pair EEG and pictures with a wrong clock. Video clip i starts at i * 95 * 1001 / 24000 s of film (3.9623 s per clip) and not at 4 * i s. See docs/01-cinebrain-data-check.md.
"""Raw season 9 EEG of subject 2, scanner artefact removed, prepared as prepare_eeg_s9.py for subject 1, after an audio check.

Usage: prepare_eeg_s9_sub02_raw.py OUT_DIR. Used because the released sub-0002 file is not in time order (see the amendment in
notes/replication_protocol_2026-12-22.md). Stops before writing the training arrays if the audio check fails.
"""
import csv
import json
import sys
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from scipy.signal import butter, resample_poly, sosfiltfilt

from common import CLIP_LEN, CLIPS_PER_EP, EPISODES, FS, FS_RAW, N_EEG, N_TRAIN_EP, OUT as OUT1, SCRATCH, SEG_LEN, SEG_PER_EP
from raw_clean200 import ROOT, template_subtract
from raw_markers import trev_times
from retrieval_data import clean_episode

out = Path(sys.argv[1])
assert not (out / "eeg_s9_200hz_uv.npy").exists()
out.mkdir(parents=True, exist_ok=True)
S9, KEEP = range(10, 20), CLIPS_PER_EP - 1


def from_raw(subj, e):
    """1000 Hz EEG from the first marker, uV, only the scanner artefact removed (no heartbeat cleaning, no filter)."""
    d = ROOT[subj] / f"{subj}_{891 + e:04d}.mff"
    r = mne.io.read_raw_egi(d, preload=True, verbose="error")
    assert r.info["sfreq"] == FS_RAW
    first = round(trev_times(d)[0] * FS_RAW)
    n = min(SEG_PER_EP, (r.n_times - first) // SEG_LEN) * SEG_LEN
    x = template_subtract(r.get_data(picks="eeg")[:N_EEG, first:first + n] * 1e6)
    return np.pad(x, ((0, 0), (0, SEG_PER_EP * SEG_LEN - n))).astype(np.float32)


print("== subject 1, training episodes: raw prepared this way against the released EEG, after clean_episode of the encoder")
old = np.load(SCRATCH / "eeg_1000hz_uv.npy", mmap_mode="r")
for e in (12, 15):
    a = from_raw("sub01", e).astype(np.float64)
    b = np.asarray(old[e * SEG_PER_EP:(e + 1) * SEG_PER_EP]).transpose(1, 0, 2).reshape(N_EEG, -1).astype(np.float64)
    a, b = [clean_episode(resample_poly(v - np.median(v, 1, keepdims=True), 1, 5, axis=1), 0.5, 40.0) for v in (a, b)]
    r = [np.corrcoef(p, q)[0, 1] for p, q in zip(a[:60], b[:60])]
    print(f"{EPISODES[e]}: correlation per channel, quartiles {np.round(np.percentile(r, [0, 25, 50, 75, 100]), 3).tolist()}", flush=True)
CLEAN = {}
for e in S9:
    CLEAN[e] = from_raw("sub02", e)
    print(EPISODES[e], "sd uV, channel quartiles", np.round(np.percentile(CLEAN[e].std(1), [0, 25, 50, 75, 100]), 1).tolist(), "missing volumes", int((np.abs(CLEAN[e]).sum(0) == 0).sum() // SEG_LEN), flush=True)
episode = lambda e: CLEAN[e].astype(np.float64)

delay = {}
for e in S9:
    with open(SCRATCH / f"sub02_beh/sub02_{e + 1}.csv", encoding="utf-8", errors="replace") as f:
        beh = next(csv.DictReader(f))
    assert EPISODES[e] in beh["stim_path"]
    v = float(beh["videoStartTime"])
    delay[e] = v if abs(v - 1.8) < 0.5 else 1.80

# audio check, settings of check_offsets.py and check_test_lag.py
F2, T, LAGS, ALPHA, S0 = 50, CLIPS_PER_EP * 200, np.arange(26), 0.1, 80
bp = butter(2, [0.3, 8], "band", fs=F2, output="sos")
z = lambda x: (x - x.mean(-1, keepdims=True)) / (x.std(-1, keepdims=True) + 1e-9)


def load(e):
    x = episode(e)
    x = sosfiltfilt(bp, resample_poly(x - np.median(x, 1, keepdims=True), 1, 20, axis=1), axis=1)
    x -= np.median(x, 0)
    tr = x.reshape(N_EEG, -1, 40)
    x = (tr - np.median(tr, 1, keepdims=True)).reshape(N_EEG, -1)
    x /= 1.4826 * np.median(np.abs(x), 1, keepdims=True) + 1e-9
    return z(np.clip(x, -4, 4))


lagged = lambda x, s: np.concatenate([np.roll(x, -(s + l), axis=1) for l in LAGS])
Y = z(sosfiltfilt(bp, np.load(SCRATCH / "audio_env_50hz.npy").reshape(30, T).astype(np.float64), axis=1))
fy, k = np.conj(np.fft.rfft(Y)), np.arange(-15 * F2, 15 * F2 + 1)
X = {e: load(e) for e in S9}
stats = {e: ((L := lagged(X[e], S0)) @ L.T / T, L @ Y[e] / T) for e in range(10, N_TRAIN_EP)}


def curve(e):
    use = [f for f in stats if f != e]
    A = np.mean([stats[f][0] for f in use], 0)
    w = np.linalg.solve(A + ALPHA * np.trace(A) / len(A) * np.eye(len(A)), np.mean([stats[f][1] for f in use], 0))
    c = np.fft.irfft(np.fft.rfft(z(w @ lagged(X[e], 0))) * fy, n=T, axis=-1) / T
    return c / c.std()


pooled, first, peak, zed = 0, 0, {}, {}
for e in S9:
    c, test = curve(e), e >= N_TRAIN_EP
    cand = list(range(30)) if test else [v for v in range(30) if v not in (18, 19)]
    own, m = c[e][k % T], c[:, 60:101].max(1)
    rank = int((m[cand] > m[e]).sum()) + 1
    peak[e], zed[e] = float(k[own.argmax()] / F2), float(m[e])
    if not test:
        pooled, first = pooled + own / np.sqrt(8), first + (rank == 1)
    print(f"{EPISODES[e]}{' (test, fixed check)' if test else ''}: own video max z {own.max():.1f} at {peak[e]:+.2f} s; at 1.2-2.0 s z {m[e]:.1f}, rank {rank} of {len(cand)} | "
          f"start used {delay[e]:.2f} s", flush=True)
near = (k >= 60) & (k <= 100)
zp = float(pooled[near].max())
print(f"pooled training episodes: max z {pooled.max():.1f} at {k[pooled.argmax()] / F2:+.2f} s; at 1.2-2.0 s {zp:.1f}; right video first {first}/8")
e2 = 11
print(f"S09E02: curve near 1.6 s {curve(e2)[e2][60:101].max():.1f}, near the logged 4.49 s {curve(e2)[e2][200:241].max():.1f}")
valid = zp > 5 and first >= 6 and abs(k[pooled.argmax()] / F2 - 1.6) < 0.5
json.dump({"valid": bool(valid), "pooled_z": zp, "first": first, "peak_s": peak, "z_1.2_2.0": zed, "delay_used": delay}, open(out / "alignment.json", "w"), indent=1)
assert valid, "audio check failed: no training"

# as prepare_eeg_s9.py
eeg, table = np.empty((len(S9) * KEEP, N_EEG, CLIP_LEN), np.float32), pd.read_csv(OUT1 / "index_s9.csv")
for n, e in enumerate(S9):
    x = episode(e)[:, round(delay[e] * FS_RAW):]
    offset = np.median(x, axis=1, keepdims=True)
    y = resample_poly(x - offset, 1, FS_RAW // FS, axis=1) + offset
    assert y.shape[1] >= KEEP * CLIP_LEN
    eeg[n * KEEP:(n + 1) * KEEP] = y[:, : KEEP * CLIP_LEN].reshape(N_EEG, KEEP, CLIP_LEN).transpose(1, 0, 2)
table["video_delay_s"] = table.episode_number.map(lambda v: round(delay[v - 1], 4))
table = table.drop(columns=["alignment_verified", "alignment_z_released", "alignment_z_raw"])
np.save(out / "eeg_s9_200hz_uv.npy", eeg)
table.to_csv(out / "index_s9.csv", index=False)
if not (out / "siglip2").exists():
    (out / "siglip2").symlink_to(OUT1 / "siglip2")
print("written", eeg.shape, "finite", bool(np.isfinite(eeg).all()), "sd uV", float(eeg.std()), table.split.value_counts().to_dict())
