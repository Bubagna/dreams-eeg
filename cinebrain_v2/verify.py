"""Second computation of the main numbers, written apart from align.py: other downsampling, FFT filter, average reference, no removal of the
scanner-locked part, regression with explicit rows of samples (no wrap-around), Pearson correlation on slices."""
import json

import numpy as np

HOME = "/home/luigi/dreams"
EEG = "/srv/projects/DREAMS/data/CineBrain_v2/processed/EEG/sub-0001/run-%02d.npy"
HZ, N = 50, 54000
LOW, HIGH = 0.5, 8.0
aud = np.load(f"{HOME}/runs/cinebrain_v2/audio_env_new_50hz.npy")[:, 6].reshape(30, N).astype(float)


def fft_band(v):
    f = np.fft.rfftfreq(v.shape[-1], 1 / HZ)
    g = 1 / (1 + np.exp(-(f - LOW) / 0.05)) / (1 + np.exp((f - HIGH) / 0.4))
    return np.fft.irfft(np.fft.rfft(v - v.mean(-1, keepdims=True)) * g, n=v.shape[-1])


def standard(v):
    return (v - v.mean(-1, keepdims=True)) / v.std(-1, keepdims=True)


def brain(run):
    w = np.load(EEG % run)
    m = np.stack([w[t].reshape(64, 40, 20).mean(2) for t in range(len(w))])
    m = np.hstack(list(m)) * 1e6
    m = fft_band(m)
    m = m - m.mean(0)
    m = m / np.percentile(np.abs(m), 68, axis=1)[:, None]
    return standard(np.clip(m, -3, 3)).T


sound = standard(fft_band(aud))
B = {r: brain(r) for r in range(1, 21)}
D = 26


def rows(b):
    """Row t holds the EEG from t to t + 0.5 s; the last D rows are dropped."""
    return np.hstack([b[d: len(b) - D + d] for d in range(D)])


G, H = {}, {}
for r in range(1, 19):
    M = rows(B[r])
    G[r], H[r] = M.T @ M, M.T @ sound[r - 1][: N - D]


def train(runs):
    g, h = sum(G[r] for r in runs), sum(H[r] for r in runs)
    return np.linalg.solve(g + 0.1 * np.mean(np.diag(g)) * np.eye(len(g)), h)


def pearson(p, a, k):
    """Correlation of the decoded envelope with the sound of k samples earlier."""
    lo, hi = max(0, k), min(len(p), N + k)
    return np.corrcoef(p[lo:hi], a[lo - k: hi - k])[0, 1]


win = range(-25, 26)
far = [k for k in range(-25000, 25001, 125) if abs(k) > 1000]
out = {}
for name, tested, coder in (("season 9 A", range(11, 19), lambda r: train([q for q in range(11, 19) if q != r])),
                            ("season 7 A", range(1, 11), lambda r: train(range(11, 19))),
                            ("season 7 B", range(1, 11), lambda r: train([q for q in range(1, 11) if q != r])),
                            ("test A", (19, 20), lambda r: train(range(11, 19)))):
    tot, res = 0, []
    for r in tested:
        p = rows(B[r]) @ coder(r)
        cand = range(30) if name == "test A" else [v for v in range(30) if v not in (18, 19)]
        noise = np.std([pearson(p, sound[v], k) for v in cand for k in far[::4]])
        c = np.array([pearson(p, sound[r - 1], k) for k in win])
        best = {v: max(pearson(p, sound[v], k) for k in win) for v in cand}
        tot = tot + c / noise
        res.append({"run": r, "r": float(c.max()), "z": float(c.max() / noise), "lag_s": list(win)[int(c.argmax())] / HZ, "rank": 1 + sum(best[v] > best[r - 1] for v in cand)})
    tot = tot / np.sqrt(len(res))
    out[name] = {"pooled_z": float(tot.max()), "lag_s": list(win)[int(tot.argmax())] / HZ, "first": sum(q["rank"] == 1 for q in res), "n": len(res), "runs": res}
    print(name, "pooled z %.1f at %+.2f s, first %d/%d" % (tot.max(), out[name]["lag_s"], out[name]["first"], len(res)))
    print("   ", " ".join("%d:%.1f@%+.2f(#%d)" % (q["run"], q["z"], q["lag_s"], q["rank"]) for q in res), flush=True)
json.dump(out, open(f"{HOME}/runs/cinebrain_v2/verify.json", "w"), indent=1, default=int)
