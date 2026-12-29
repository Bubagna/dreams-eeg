"""Broadband audio envelope at 50 Hz for the 8100 clips, read directly from the audio tar."""
import io
import sys
import tarfile
import wave
from collections import Counter

import av
import numpy as np

from common import SCRATCH

FS = 50
env, info = np.full((8100, 4 * FS), np.nan, np.float32), Counter()
with tarfile.open(sys.argv[1], "r|", bufsize=1 << 24) as tar:
    for m in tar:
        stem, _, ext = m.name.split("/")[-1].partition(".")
        if not m.isfile() or not stem.isdigit() or int(stem) >= 8100:
            continue
        with av.open(io.BytesIO(tar.extractfile(m).read())) as c:
            sr = c.streams.audio[0].rate
            x = np.concatenate([f.to_ndarray().reshape(-1, 1) if f.format.is_planar and f.layout.nb_channels == 1
                                else (f.to_ndarray().T if f.format.is_planar else f.to_ndarray().reshape(-1, f.layout.nb_channels))
                                for f in c.decode(audio=0)]).astype(np.float32)
        x /= 32768 if np.abs(x).max() > 2 else 1
        info[(ext, sr, x.shape[1], round(len(x) / sr, 3))] += 1
        x = x.mean(1)[: 4 * sr]
        x = np.pad(x, (0, 4 * sr - len(x)))
        env[int(stem)] = np.sqrt((x.reshape(4 * FS, -1) ** 2).mean(1)) ** 0.6
print(info, "missing", int(np.isnan(env[:, 0]).sum()))
np.save(SCRATCH / "audio_env_50hz.npy", env)
