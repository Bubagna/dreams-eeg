"""Second computation of the main ridge number at the right clock. Shares no function with base.py, ridge.py or the older scripts.

Different on purpose: filter in the frequency domain, average reference, no whitening of the electrodes, 25 Hz grid, kernel (dual) form of the regression solved by
Cholesky on the GPU, picture space from a singular value decomposition, position removed with a Gaussian smoother, ranks from scipy, own random shifts.
Same by definition: allowed episodes, film times, 0-1 s of EEG, grid of settings, nested choice. The heartbeat cleaning of subjects 2 and 6 is read from file.
Usage: second.py [FRAMES_PER_CLIP]
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from scipy.stats import rankdata

home, data = Path.home() / "dreams", Path("/srv/projects/DREAMS/data")
clock = float(sys.argv[1]) if len(sys.argv) > 1 else 95.0
SEC = 1001 / 24000
start = {"2": [2.0782, 1.89, 1.8507, 1.8454, 1.8648, 1.8294, 1.8090, 2.0987], "6": [v + 0.09 for v in (1.7368, 1.7439, 1.7350, 1.7028, 1.9843, 1.6962, 1.7498, 1.9894)]}
dev = "cuda"


def recording(who, k):
    """k = 1..8, volts or microvolts do not matter: every channel is scaled."""
    if who == "1":
        a = np.load(data / f"CineBrain_v2/processed/EEG/sub-0001/run-{10 + k}.npy")
        return np.concatenate([a[j] for j in range(len(a))], axis=1).astype(float), 1000, 0.0
    return np.load(home / f"scratch/raw200/sub0{who}_{k}.npz")["obs"].astype(float), 200, start[who][k - 1]


def grid25(who, k):
    x, fs, t0 = recording(who, k)
    x = x - np.median(x, axis=1)[:, None]
    n = x.shape[1]
    f = np.fft.rfftfreq(n, 1 / fs)
    gain = np.clip((f - 0.35) / 0.3, 0, 1) * np.clip((12.0 - f) / 2, 0, 1)
    F = np.fft.rfft(x, axis=1) * gain
    keep = int(round(n / fs * 25))
    y = np.fft.irfft(F[:, :keep // 2 + 1] * np.exp(2j * np.pi * f[:keep // 2 + 1] * t0), n=keep, axis=1)  # moved so that sample 0 is the film start
    m = keep // 20 * 20
    slow = np.median(y[:, :m].reshape(64, -1, 20), axis=1)
    y = y - np.tile(slow, keep // 20 + 1)[:, :keep]
    y = y / (np.percentile(np.abs(y), 68, axis=1)[:, None] + 1e-12)
    y = np.clip(y - y.mean(0), -5, 5)
    return y / y.std(1)[:, None]


pictures = np.load(data / "processed/cinebrain_sub01/siglip2/frame_embeddings.npy", mmap_mode="r")
V, when = {}, []
for k in range(1, 9):
    v = np.array(pictures[2700 + 270 * (k - 1): 2700 + 270 * (k - 1) + 269], dtype=float)
    V[k] = v - v.reshape(-1, 1152).mean(0)
for i in range(269):
    for j in range(8):
        when.append((clock * i + 6 + 12 * j) * SEC)
take = np.rint(np.array(when) * 25).astype(int)[:, None] + np.arange(26)
al, dm = [0.01, 0.1, 1, 10, 100], [8, 32, 128]


def space(train):
    template = gaussian_filter1d(np.mean([V[k].mean(1) for k in train], 0), 8, axis=0, mode="nearest")
    stack = torch.tensor(np.concatenate([V[k].reshape(-1, 1152) for k in train]), device=dev)
    _, s, vt = torch.linalg.svd(stack.T @ stack)
    return template, vt[:128].T / (s[:128] / len(stack)) ** 0.25


def ranks(score):
    return (np.apply_along_axis(rankdata, 1, score) - 1) / 268


def cosine(a, b):
    a, b = a - a.mean(0), b - b.mean(0)
    return (a @ b.T) / np.outer(np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1))


def fit_and_score(K, train, tests):
    """K: kernel between all frames of all episodes."""
    n = 2152
    idx = torch.cat([torch.arange((k - 1) * n, k * n) for k in train]).to(dev)
    template, P = space(train)
    target = lambda k: torch.tensor(V[k] - template[:, None], device=dev).reshape(n, 1152) @ P
    Z = torch.cat([target(k) for k in train]).to(torch.float32)
    A = K[idx][:, idx]
    scale = float(torch.diagonal(A).sum()) / 1664
    out = {}
    for a in al:
        L = torch.linalg.cholesky(A + a * scale * torch.eye(len(idx), device=dev))
        W = torch.cholesky_solve(Z, L)
        for k in tests:
            p, y = (K[(k - 1) * n:k * n][:, idx] @ W).cpu().double().numpy(), target(k).cpu().numpy()
            for d in dm:
                q, z = p[:, :d].reshape(269, 8, d), y[:, :d].reshape(269, 8, d)
                out[k, a, d, "mean"] = cosine(q.mean(1), z.mean(1))
                out[k, a, d, "seq"] = cosine(q.reshape(269, -1), z.reshape(269, -1))
    return out


rows = {}
for who in ("1", "2", "6"):
    X = np.concatenate([(lambda q: q - q.mean(0))(grid25(who, k)[:, take].transpose(1, 0, 2).reshape(2152, -1)) for k in range(1, 9)])
    X = torch.tensor(X, dtype=torch.float32, device=dev)
    K = X @ X.T
    settings = [(a, d, l) for a in al for d in dm for l in ("mean", "seq")]
    inner = {}
    for a in range(1, 9):
        for b in range(a + 1, 9):
            r = fit_and_score(K, [k for k in range(1, 9) if k not in (a, b)], [a, b])
            for (k, *g), s in r.items():
                inner[(a + b - k), k, tuple(g)] = ranks(s).diagonal().mean()
    for o in range(1, 9):
        best = max(settings, key=lambda g: np.mean([inner[o, k, g] for k in range(1, 9) if k != o]))
        R = ranks(fit_and_score(K, [k for k in range(1, 9) if k != o], [o])[(o, *best)])
        rows[who, o] = [np.mean([R[i, (i + s) % 269] for i in range(269)]) for s in range(269)]
    print(who, "mean rank", round(float(np.mean([rows[who, o][0] for o in range(1, 9)])), 4), [round(float(rows[who, o][0]), 3) for o in range(1, 9)], flush=True)

rng = np.random.RandomState(77)
result = {}
for name, group in (("pooled", ("1", "2", "6")), ("1", ("1",)), ("2", ("2",)), ("6", ("6",))):
    m = np.array([np.mean([rows[w, o] for w in group], 0) for o in range(1, 9)])
    true = m[:, 0].mean()
    chance = np.array([np.mean([m[o, rng.randint(5, 265)] for o in range(8)]) for _ in range(10000)])
    result[name] = {"rank": float(true), "p": float((1 + (chance >= true).sum()) / 10001), "sd": float(chance.std())}
    print(name, result[name])
json.dump(result, open(home / f"runs/cinebrain_clock/second_{clock:g}.json", "w"), indent=1)
