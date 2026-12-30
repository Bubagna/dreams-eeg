"""Sound minus picture time of the opening titles in every episode, from the published clips only. No EEG."""
import json

import numpy as np

from paths import EPISODES, OLD, RUNS

env = np.load(RUNS / "audio_env_new_50hz.npy")[:, 6].reshape(30, -1).astype(float)
g = np.load(OLD / "gray_frames.npy", mmap_mode="r")
frames = np.stack([np.asarray(g[e * 270:(e + 1) * 270, :32, ::4, ::4]).reshape(270 * 32, -1) for e in range(30)]).astype(np.float32)
frames -= frames.mean(-1, keepdims=True)
frames /= np.linalg.norm(frames, axis=-1, keepdims=True) + 1e-6


def match_audio(tpl, x):
    n = len(tpl)
    t = (tpl - tpl.mean()) / tpl.std()
    c = np.correlate(x, t, "valid")
    s = np.cumsum(np.r_[0, x])
    q = np.cumsum(np.r_[0, x ** 2])
    v = (q[n:] - q[:-n]) / n - ((s[n:] - s[:-n]) / n) ** 2
    r = c / n / np.sqrt(np.maximum(v, 1e-12))
    return r


def match_video(tpl, x):
    s = x @ tpl.T
    n = len(tpl)
    return np.array([np.trace(s[i:i + n]) for i in range(len(x) - n + 1)]) / n


def sub(r, k):
    """Sub-sample position of the peak."""
    if 0 < k < len(r) - 1:
        a, b, c = r[k - 1:k + 2]
        return k + 0.5 * (a - c) / (a - 2 * b + c)
    return float(k)


out = {}
for ref, other in ((10, 11), (13, 14), (16, 17)):
    # the song is the 12 s piece of the reference that comes back best in another episode of the same season
    W = 12
    starts = np.arange(0, 600, 2)
    a = np.array([match_audio(env[ref, s * 50:(s + W) * 50], env[other]).max() for s in starts])
    sa = int(starts[a.argmax()])
    b = [(match_video(frames[ref, s * 8:(s + W) * 8], frames[other]).max(), s) for s in range(max(0, sa - 6), sa + 7, 2)]
    sv = max(b)[1]
    print(f"reference {EPISODES[ref]}: song at {sa} s (r {a.max():.3f}, next pieces {np.sort(a)[-6:].round(2)}), pictures at {sv} s (r {max(b)[0]:.3f})")
    rows = []
    for e in range(30):
        ra = match_audio(env[ref, sa * 50:(sa + W) * 50], env[e])
        rv = match_video(frames[ref, sv * 8:(sv + W) * 8], frames[e])
        ta, tv = sub(ra, int(ra.argmax())) / 50 - sa, sub(rv, int(rv.argmax())) / 8 - sv
        far = np.abs(np.arange(len(rv)) - rv.argmax()) > 16
        rows.append((ta - tv, float(ra.max()), float(rv.max()), float(rv[far].max()), ta + sa, tv + sv))
        print(f"   {EPISODES[e]}: song at {ta + sa:7.2f} s (r {ra.max():.2f}), pictures at {tv + sv:7.2f} s (r {rv.max():.2f}, elsewhere {rv[far].max():.2f}) | sound minus picture {ta - tv:+.2f} s")
    out[EPISODES[ref]] = {EPISODES[e]: [float(v) for v in rows[e]] for e in range(30)}
json.dump(out, open(RUNS / "theme.json", "w"), indent=1)
