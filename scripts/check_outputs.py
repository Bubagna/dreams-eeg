"""Consistency of the season 9 EEG, its index table and the SigLIP rows."""
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

from common import CLIPS, CLIPS_PER_EP, OUT, SCRATCH, SEG_PER_EP

x = np.load(OUT / "eeg_s9_200hz_uv.npy", mmap_mode="r")
t = pd.read_csv(OUT / "index_s9.csv")
F, V = np.load(OUT / "siglip2/frame_embeddings.npy", mmap_mode="r"), np.load(OUT / "siglip2/clip_embeddings.npy")
print("EEG", x.shape, x.dtype, "NaN/Inf", int((~np.isfinite(x)).sum()), "sd uV", float(np.std(x)), "| index", len(t), "| siglip", V.shape)
assert len(t) == len(x) and (t.row == np.arange(len(t))).all() and t["clip"].is_unique
assert (t.siglip_row == t["clip"]).all() and (t["clip"] == (t.episode_number - 1) * CLIPS_PER_EP + t.clip_in_episode).all()
assert not set(t[t.split == "train"].episode) & set(t[t.split == "test"].episode)
print("split", t.split.value_counts().to_dict(), "verified", t.groupby("split").alignment_verified.sum().to_dict(), "missing videos", sum(not (CLIPS.parent / v).exists() for v in t.video), "missing captions", int(t.caption.isna().sum()))
pk = np.load(OUT / "eeg_s9_peak_uv.npy")
print("clips with any channel above 150 uV:", {s: round(float((pk[t.split == s].max(1) > 150).mean()), 2) for s in ("train", "test")})
raw = np.load(SCRATCH / "eeg_1000hz_uv.npy", mmap_mode="r")
lo, hi = butter(4, 20, fs=200, output="sos"), butter(4, 20, fs=1000, output="sos")
rng, r, wrong = np.random.default_rng(0), [], []
for i in rng.choice(len(t), 40, replace=False):
    e = t.episode_number[i] - 1
    y = raw[e * SEG_PER_EP:(e + 1) * SEG_PER_EP].transpose(1, 0, 2).reshape(64, -1)
    s = round(t.video_delay_s[i] * 1000) + t.clip_in_episode[i] * 4000
    f = lambda a: sosfiltfilt(hi, y[:, a:a + 4000].astype(float))[:, ::5].ravel()
    z = sosfiltfilt(lo, x[i].astype(float)).ravel()
    r.append(np.corrcoef(f(s), z)[0, 1])
    wrong.append(np.corrcoef(f(max(s - 1750, 0)), z)[0, 1])
print("below 20 Hz, resampled vs original at the expected position: min r %.5f; 1.75 s earlier: median r %.3f" % (min(r), np.median(wrong)))
