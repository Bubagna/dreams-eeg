# WARNING (30 Dec 2026): the clip numbers written here pair EEG and pictures with a wrong clock. Video clip i starts at i * 95 * 1001 / 24000 s of film (3.9623 s per clip) and not at 4 * i s. See docs/01-cinebrain-data-check.md.
"""Season 9 EEG of subject 1 (rows of episodes 11-20), corrected for the delay between trigger and video onset.

The released segments start at the scanner trigger, the video starts videoStartTime seconds later. Sample t of the video
is therefore read at sample t + videoStartTime of the episode. The last clip of each episode loses its end and is dropped.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import resample_poly

from common import CLIP_LEN, CLIPS_PER_EP, EPISODES, FS, FS_RAW, N_CLIPS, N_EEG, N_TRAIN_EP, OUT, RAW, SCRATCH, SEG_PER_EP

BEH = Path(sys.argv[1])
# Audio decoder evidence per episode: z of the episode's own video at a lag of 1.2..2.0 s, on the released EEG and on the raw
# EEG (check_season7.py, check_test_lag.py, check_raw_audio.py). Verified = the own video ranks first there among all videos
# in at least one of the two. The test episodes had one fixed check, on the released EEG only.
Z = {10: (4.1, 4.8), 11: (3.5, 4.3), 12: (3.7, 5.0), 13: (2.3, 4.3), 14: (4.3, 6.3), 15: (6.3, 8.1), 16: (4.4, 4.8), 17: (2.2, 5.5),
     18: (3.2, None), 19: (3.5, None)}
KEEP = CLIPS_PER_EP - 1

raw = np.load(SCRATCH / "eeg_1000hz_uv.npy", mmap_mode="r")
captions = {int(Path(c["video"]).stem): c["text"] for c in json.load(open(RAW / "captions-qwen-2.5-vl-7b.json"))}
eps = range(10, 20)
eeg = np.empty((len(eps) * KEEP, N_EEG, CLIP_LEN), np.float32)
rows = []
for n, e in enumerate(eps):
    with open(BEH / f"sub01_{e + 1}.csv", encoding="utf-8", errors="replace") as f:
        beh = next(csv.DictReader(f))
    assert EPISODES[e] in beh["stim_path"], (e, beh["stim_path"])
    delay = float(beh["videoStartTime"])
    x = raw[e * SEG_PER_EP:(e + 1) * SEG_PER_EP].transpose(1, 0, 2).reshape(N_EEG, -1).astype(np.float64)
    x = x[:, round(delay * FS_RAW):]
    offset = np.median(x, axis=1, keepdims=True)
    y = resample_poly(x - offset, 1, FS_RAW // FS, axis=1) + offset
    assert y.shape[1] >= KEEP * CLIP_LEN
    eeg[n * KEEP:(n + 1) * KEEP] = y[:, : KEEP * CLIP_LEN].reshape(N_EEG, KEEP, CLIP_LEN).transpose(1, 0, 2)
    for k in range(KEEP):
        c = e * CLIPS_PER_EP + k
        rows.append({"row": n * KEEP + k, "episode": EPISODES[e], "episode_number": e + 1, "clip_in_episode": k, "clip": c,
                     "siglip_row": c, "video": f"clips/{c:06d}.mp4", "split": "train" if e < N_TRAIN_EP else "test",
                     "video_delay_s": round(delay, 4), "alignment_verified": e in Z, "alignment_z_released": Z[e][0], "alignment_z_raw": Z[e][1], "caption": captions[c]})
table = pd.DataFrame(rows)
train = (table.split == "train").to_numpy()
np.save(OUT / "eeg_s9_200hz_uv.npy", eeg)
np.save(OUT / "eeg_s9_peak_uv.npy", np.abs(eeg).max(-1))
np.savez(OUT / "eeg_s9_train_stats.npz", mean=eeg[train].mean((0, 2), dtype=np.float64), std=eeg[train].std((0, 2), dtype=np.float64))
table.to_csv(OUT / "index_s9.csv", index=False)
print(eeg.shape, eeg.dtype, table.split.value_counts().to_dict(), table.groupby("episode").agg(delay=("video_delay_s", "first"), ok=("alignment_verified", "first")).to_string())
