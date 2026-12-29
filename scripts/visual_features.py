"""Per-frame mean luminance and frame change for all 8100 clips."""
from concurrent.futures import ProcessPoolExecutor

import av
import numpy as np

from common import CLIPS, SCRATCH


def features(i):
    with av.open(str(CLIPS / f"{i:06d}.mp4")) as c:
        s = c.streams.video[0]
        frames = np.stack([f.reformat(width=96, height=64, format="gray").to_ndarray() for f in c.decode(video=0)]).astype(np.float32)
        info = (len(frames), float(s.average_rate), s.codec_context.width, s.codec_context.height, len(c.streams.audio))
    return info, frames


if __name__ == "__main__":
    with ProcessPoolExecutor(8) as pool:
        res = list(pool.map(features, range(8100), chunksize=20))
    infos = [r[0] for r in res]
    print({k: infos.count(k) for k in set(infos)})
    n = min(k[0] for k in infos)
    np.save(SCRATCH / "gray_frames.npy", np.stack([r[1][:n] for r in res]).astype(np.uint8))
