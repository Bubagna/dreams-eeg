# WARNING (30 Dec 2026): the times of the pictures used here are wrong. Video clip i starts at i * 95 * 1001 / 24000 s of film (3.9623 s per clip) and not at 4 * i s. See docs/01-cinebrain-data-check.md.
"""H1 with the atom animations between scenes: when does their jingle come, relative to the picture?

Atom frames are found by similarity with the title frames (SigLIP, 2 per second). The audio around them is averaged and
compared with the average of the season 9 episodes, always leaving out the episode being tested.
"""
import numpy as np

from common import EPISODES, OUT, SCRATCH

FS, W = 25, 8 * 25
F = np.load(OUT / "siglip2/frame_embeddings.npy", mmap_mode="r")
S = np.load(SCRATCH / "audio_logspec_25hz.npy")[:5400].reshape(20, -1, 24)
S = S[:, :, S.std((0, 1)) > 0]
S = (S - S.mean(1, keepdims=True)) / S.std(1, keepdims=True)
proto = np.asarray(F[np.arange(0, 5400, 270)])[:, 3:5].reshape(-1, 1152)
proto = proto.mean(0) / np.linalg.norm(proto.mean(0))
sim = (np.asarray(F).reshape(-1, 1152) @ proto).reshape(20, -1)
print("similarity to the atom prototype: percentiles 50/90/99/99.5", np.round(np.percentile(sim, [50, 90, 99, 99.5]), 3))
thr = (np.percentile(sim, 50) + np.percentile(sim, 99.9)) / 2
frame_t = (np.arange(270 * 8) // 8) * 4 + np.tile(np.arange(2, 33, 4) / 8, 270)
A, events = np.zeros((20, 2 * W + 1, S.shape[2])), []
for e in range(20):
    on = np.flatnonzero(sim[e] > thr)
    groups = np.split(on, np.flatnonzero(np.diff(on) > 4) + 1) if len(on) else []
    c = np.array([frame_t[g].mean() for g in groups])
    c = c[(c > 10) & (c < 1070)]
    events.append(c)
    A[e] = np.mean([S[e, int(round(x * FS)) - W: int(round(x * FS)) + W + 1] for x in c], 0) if len(c) else 0
A -= A.mean(1, keepdims=True)
print("threshold", round(float(thr), 3), "events per episode", [len(c) for c in events])
n = np.array([len(c) for c in events])
lags = np.arange(-6 * FS, 6 * FS + 1)


def shift(a, ref):
    r = []
    for l in lags:
        x, y = (a[l:], ref[: len(ref) - l]) if l >= 0 else (a[:l], ref[-l:])
        r.append(np.corrcoef(x.ravel(), y.ravel())[0, 1])
    r = np.array(r)
    z = (r - np.median(r)) / (1.4826 * np.median(np.abs(r - np.median(r))))
    return lags[r.argmax()] / FS, r.max(), z.max()


avg = lambda es: np.average(A[es], axis=0, weights=n[es])
s9 = list(range(10, 20))
en = np.abs(avg(s9)).mean(1)
print("season 9 average: audio deviates most from normal at %+.2f s after the animation centre" % ((en.argmax() - W) / FS))
print("season 7 average against season 9: shift %+.2f s, r %.2f, z %.1f" % shift(avg(list(range(10))), avg(s9)))
en = [np.abs(avg(g)).mean(1).reshape(-1)[:-1].reshape(-1, 10).mean(1) for g in (s9, list(range(10)))]
print("deviation of the audio every 0.4 s from -8 s, season 9:", np.round(en[0], 2), "\nseason 7:", np.round(en[1], 2))
half = [[events[e][i::2] for e in range(20)] for i in (0, 1)]
for e in range(20):
    l, r, z = shift(A[e], avg([x for x in s9 if x != e]))
    print(f"{EPISODES[e]}: {n[e]:2d} animations, jingle shifted by {l:+.2f} s against season 9 (r {r:.2f}, z {z:.1f}); two halves of the animations: " + " ".join(
        "%+.2f" % shift((lambda a: a - a.mean(0))(np.mean([S[e, int(round(x * FS)) - W: int(round(x * FS)) + W + 1] for x in half[i][e]], 0)), avg([x for x in s9 if x != e]))[0] for i in (0, 1)))
