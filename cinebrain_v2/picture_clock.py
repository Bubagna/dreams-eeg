"""How much film does one published video clip cover? No EEG. Plan in the protocol log."""
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import av
import numpy as np
from huggingface_hub import HfApi
from scipy.signal import butter, sosfiltfilt

from paths import EPISODES, OLD, REPO, REV, RUNS

CLIPS = Path("/srv/projects/DREAMS/data/extracted/CineBrain/clips")
FPS = 24000 / 1001
out = {}

# 1. same files?
api = HfApi()
new = {}
for ep in EPISODES:
    for f in api.list_repo_tree(REPO, f"stimuli/video/{ep}", revision=REV, repo_type="dataset"):
        new[Path(f.path).stem] = (f.lfs.sha256 if f.lfs else None, f.blob_id, f.size)


def same(k):
    b = (CLIPS / f"{k}.mp4").read_bytes()
    s, blob, size = new[k]
    return len(b) == size and (hashlib.sha256(b).hexdigest() == s if s else hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest() == blob)


with ThreadPoolExecutor(6) as pool:
    eq = list(pool.map(same, sorted(new)))
out["same_video_files"] = [int(sum(eq)), len(eq)]
with av.open(str(CLIPS / "002700.mp4")) as c:
    s = c.streams.video[0]
    print("clip 002700:", s.width, s.height, "rate", s.average_rate, "frames", s.frames, "duration", float(s.duration * s.time_base))
print("1. video clips identical to the new version:", out["same_video_files"], flush=True)

# 2. borders
g = np.load(OLD / "gray_frames.npy", mmap_mode="r")
G = lambda i, k: np.asarray(g[i, k]).astype(np.float32)
i = np.array([j for j in range(8099) if (j + 1) % 270])
D = {k: np.empty(len(i)) for k in ("inside 30-31", "inside 31-32", "32 to next 0", "31 to next 0", "32 to next 1", "30-32")}
for n, j in enumerate(i):
    a, b, c, x, y = G(j, 30), G(j, 31), G(j, 32), G(j + 1, 0), G(j + 1, 1)
    for k, (p, q) in zip(D, ((a, b), (b, c), (c, x), (b, x), (c, y), (a, c))):
        D[k][n] = np.abs(p - q).mean()
ok = (D["30-32"] < 15) & (D["32 to next 1"] < 15) & (D["30-32"] > 1.0)
print("2. median frame difference near the borders without a cut (3 film frames apart = 'inside')")
out["borders"] = {}
for name, lo in (("Season 7", 0), ("Season 9", 2700), ("Season 11", 5400)):
    s = ok & (i >= lo) & (i < lo + 2700)
    r = {k: float(np.median(v[s])) for k, v in D.items()}
    rel = D["31 to next 0"][s] < D["inside 31-32"][s]
    r["share: next 0 nearer to 31 than 32 is"] = float(rel.mean())
    r["by sixth of the episode"] = [round(float((D["31 to next 0"] < D["inside 31-32"])[s & ((i % 270) // 45 == b)].mean()), 2) for b in range(6)]
    out["borders"][name] = r
    print("  ", name, int(s.sum()), {k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)

# 3. picture motion against sound for different clocks
F8 = 8
TN = 1080 * F8
bv = butter(2, [0.2, 3.5], "band", fs=F8, output="sos")
z = lambda x: (x - x.mean(-1, keepdims=True)) / (x.std(-1, keepdims=True) + 1e-9)
env = np.load(RUNS / "audio_env_new_50hz.npy")[:, 2].reshape(30, -1).astype(float)
M = []
for e in range(30):
    x = np.asarray(g[e * 270:(e + 1) * 270]).astype(np.float32)
    d = np.abs(np.diff(x, axis=1)).reshape(270, 32, 8, 8, 12, 8).mean((3, 5)).reshape(270, 32, 96)
    M.append(np.log1p(d))
A = np.stack([z(sosfiltfilt(bv, np.interp((np.arange(TN) + 0.5) / F8, (np.arange(54000) + 0.5) / 50, np.convolve(env[e], np.ones(6) / 6, "same")))) for e in range(30)])
FA = np.conj(np.fft.rfft(A))
t = (np.arange(TN) + 0.5) / F8


def features(e, N):
    """Motion between sampled frames k and k+1 of clip i sits at film time (N i + 3 k + 1.5) / fps."""
    film = ((N * np.arange(270))[:, None] + 3 * np.arange(32) + 1.5).ravel() / FPS
    o = np.argsort(film)
    v = M[e].reshape(-1, 96)[o]
    w = np.stack([np.interp(t, film[o], v[:, j]) for j in range(96)])
    # after the last picture there is nothing: zero after filtering
    w = z(np.clip(z(sosfiltfilt(bv, w, axis=1)), -4, 4))
    w[:, t > film.max()] = 0
    return np.concatenate([np.roll(w, -l, axis=1) for l in range(-4, 5)])


KK = np.arange(-15 * F8, 15 * F8 + 1)


def run(N, train, test):
    R = {e: features(e, N) for e in set(train) | set(test)}
    C = {e: R[e] @ R[e].T / TN for e in train}
    b = {e: R[e] @ A[e] / TN for e in train}
    P, cur = {}, {}
    for e in test:
        grp = [f for f in train if f != e]
        Q = np.mean([C[f] for f in grp], 0)
        w = np.linalg.solve(Q + 0.1 * np.trace(Q) / len(Q) * np.eye(len(Q)), np.mean([b[f] for f in grp], 0))
        P[e] = w @ R[e]
        c = np.fft.irfft(np.fft.rfft(z(P[e])) * FA, n=TN) / TN
        cur[e] = c / c.std()
    return P, cur


S9 = list(range(10, 20))
print("3. Season 9, sound against picture motion, for N film frames per clip")
out["clock"] = []
for N in np.arange(92, 100.01, 0.25):
    P, cur = run(N, S9, S9)
    q = np.sum([cur[e][e, KK % TN] for e in S9], 0) / np.sqrt(10)
    h = []
    for sl in (slice(0, TN // 2), slice(TN // 2, TN)):
        L = TN // 2
        c = np.array([np.fft.irfft(np.fft.rfft(z(P[e][sl])) * np.conj(np.fft.rfft(z(A[:, sl]))), n=L) for e in S9])
        c /= c.std((1, 2), keepdims=True)
        y = np.sum([c[n, e, KK % L] for n, e in enumerate(S9)], 0) / np.sqrt(10)
        h.append((round(float(y.max()), 1), float(KK[y.argmax()] / F8)))
    r1 = int(sum(cur[e][:, np.arange(-3, 4)].max(1).argmax() == e for e in S9))
    out["clock"].append({"N": float(N), "z": float(q.max()), "lag_s": float(KK[q.argmax()] / F8), "z0": float(q[np.abs(KK) <= 2].max()), "first": r1, "halves": h})
    print(f"   N {N:6.2f}: z {q.max():5.1f} at {KK[q.argmax()] / F8:+.2f} s, near zero {q[np.abs(KK) <= 2].max():5.1f}, right episode first {r1}/10, halves {h}", flush=True)
best = max(out["clock"], key=lambda d: d["z0"])["N"]
print("best near zero: N", best)

# 4. per-episode sound minus picture with the clock fixed at 95 if confirmed
print("4. N 95: shift of the picture against the sound, episode by episode (> 0: the picture comes later than the sound)")
P, cur = run(95, S9, list(range(30)))
theme = json.load(open(RUNS / "theme.json"))
out["episodes"] = []
for e in range(30):
    q = cur[e][e, KK % TN]
    w = np.delete(cur[e], e, 0)
    nul = np.concatenate([w[:, (KK + s) % TN].max(1) for s in range(0, TN, 31 * F8)])
    th = []
    for ref in ("S09E04", "S09E07"):
        r, rr = theme[ref][EPISODES[e]], theme[ref][ref]
        film = lambda tv: (N95 := 95 * np.floor(tv / 4) + 24 * (tv % 4)) / FPS
        th.append((film(r[5]) - film(rr[5])) - (r[4] - rr[4]))
    d = {"episode": EPISODES[e], "z": float(q.max()), "lag_s": float(KK[q.argmax()] / F8), "p": float((1 + (nul >= q.max()).sum()) / (1 + len(nul))), "song": [round(float(v), 2) for v in th]}
    out["episodes"].append(d)
    print("  ", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()})
json.dump(out, open(RUNS / "picture_clock.json", "w"), indent=1)
