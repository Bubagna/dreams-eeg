"""Loudness envelope at 50 Hz of the published audio, one per channel and one for the mean of the channels.

The audio is downloaded one episode at a time to a temporary folder of this job, checked, read and removed.
"""
import hashlib
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import av
import numpy as np
from huggingface_hub import HfApi, snapshot_download

from paths import EPISODES, FS, REPO, REV, RUNS

api = HfApi()
env = np.full((8100, 7, 4 * FS), np.nan, np.float32)
info, layouts = Counter(), Counter()


def read(p):
    with av.open(str(p)) as c:
        s = c.streams.audio[0]
        x = np.concatenate([f.to_ndarray() for f in c.decode(audio=0)], 1).astype(np.float32)
        sr, lay = s.rate, s.layout.name
    n = x.shape[1]
    x = np.vstack([x[:6], x.mean(0, keepdims=True)])[:, : 4 * sr]
    x = np.pad(x, ((0, 0), (0, 4 * sr - x.shape[1])))
    return np.sqrt((x.reshape(7, 4 * FS, -1) ** 2).mean(-1)) ** 0.6, (p.suffix, sr, lay, round(n / sr, 4))


for e, ep in enumerate(EPISODES):
    meta = {Path(f.path).name: f for f in api.list_repo_tree(REPO, f"stimuli/audio/{ep}", revision=REV, repo_type="dataset")}
    with tempfile.TemporaryDirectory(prefix="cbv2_audio_") as tmp:
        for k in range(5):
            try:
                snapshot_download(REPO, revision=REV, repo_type="dataset", local_dir=tmp, allow_patterns=f"stimuli/audio/{ep}/*", max_workers=8)
                break
            except Exception as err:
                print("retry", ep, type(err).__name__, flush=True)
                time.sleep(60 * (k + 1))
        files = sorted((Path(tmp) / f"stimuli/audio/{ep}").iterdir())
        assert [int(p.stem) for p in files] == list(range(e * 270, (e + 1) * 270)), ep
        bad = 0
        for p in files:
            f = meta[p.name]
            bad += p.stat().st_size != f.size or (f.lfs is not None and hashlib.sha256(p.read_bytes()).hexdigest() != f.lfs.sha256)
        with ThreadPoolExecutor(6) as pool:
            for p, (v, i) in zip(files, pool.map(read, files)):
                env[int(p.stem)] = v
                info[i] += 1
    print(ep, "files", len(files), "checksum errors", bad, dict(info), flush=True)
    info.clear()
    assert bad == 0
np.save(RUNS / "audio_env_new_50hz.npy", env)
print("missing", int(np.isnan(env).any((1, 2)).sum()))
