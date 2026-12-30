"""As verify2.py (b, c), with the decoder window of confirm.py (-0.4 to 1.0 s) and Season 9 as a reference."""
import csv
import json

import numpy as np

src = open("verify.py").read().split("win = range(-25, 26)")[0].split("sound = standard(fft_band(aud))")
exec(src[0])
exec("D = 26\ndef rows" + src[1].split("def rows")[1].split("G, H = {}, {}")[0])
ENV = np.load(f"{HOME}/runs/cinebrain_v2/audio_env_new_50hz.npy").astype(float)
centre = standard(fft_band(ENV[:, 2].reshape(30, N)))
SH = [1.16, 1.32, 2.24, 1.92, 0.92, -0.92, 1.44, 1.76, 2.08, -0.20]
JOINT = [1.12, 1.12, 2.24, 1.92, 0.92, None, 1.48, 1.60, 2.12, 0.0]
out = {}


def rows(b):
    """EEG from -0.4 to +1.0 s around each sample, every 40 ms; samples outside the recording are zero."""
    z0 = np.zeros((50, 64))
    v = np.vstack([z0[:20], b, z0])
    return np.hstack([v[20 + d: 20 + d + N] for d in range(-20, 51, 2)]).astype(np.float32)


def cut(m):
    return m[: N - D]



def raw(s, e):
    ep = e + 1
    t = float(list(csv.DictReader(open(f"/srv/projects/DREAMS/data/CineBrain_v2/rawdata/behavior/sub-000{s}/run-{ep:02d}.csv", encoding="utf-8-sig")))[0]["videoStartTime"])
    d = "raw50" if s == 1 else "raw50_sub02"
    name = f"07{ep:02d}" if e < 10 else f"09{ep - 10:02d}"
    x = np.load(f"{HOME}/scratch/{d}/sub0{s}_{name}.npy").astype(float)[:, int(50 * t):]
    x = np.pad(x[:, :N], ((0, 0), (0, max(0, N - x.shape[1]))))
    m = fft_band(x)
    m = m - m.mean(0)
    m = m / np.percentile(np.abs(m), 68, axis=1)[:, None]
    return standard(np.clip(m, -3, 3)).T


def pearson(p, a, k):
    lo, hi = max(0, k), min(len(p), N + k)
    return np.corrcoef(p[lo:hi], a[lo - k: hi - k])[0, 1]


rng = np.random.default_rng(3)
for name, load, train in (("subject 1, raw EEG", lambda e: raw(1, e), list(range(10, 18))), ("subject 2, raw EEG", lambda e: raw(2, e), [10] + list(range(12, 18))), ("subject 1, new files", lambda e: brain(e + 1), list(range(10, 18)))):
    Gm = Hm = 0
    q = {}
    for e in train:
        M = cut(rows(load(e)))
        q[e] = (M.T @ M).astype(float), M.T @ centre[e][: N - D]
        Gm, Hm = Gm + q[e][0], Hm + q[e][1]
    w = np.linalg.solve(Gm + 0.1 * np.mean(np.diag(Gm)) * np.eye(len(Gm)), Hm)
    ref = []
    for e in train:
        g1, h1 = Gm - q[e][0], Hm - q[e][1]
        d9 = rows(load(e)) @ np.linalg.solve(g1 + 0.1 * np.mean(np.diag(g1)) * np.eye(len(g1)), h1)
        ref.append(max(pearson(d9, centre[e], d) for d in (-5, 0, 5)))
    print("(ref) %s, Season 9 at the logged time: mean r %.4f" % (name, np.mean(ref)), np.round(ref, 3), flush=True)
    out[f"{name} | season 9"] = [float(v) for v in ref]
    P = [rows(load(e)) @ w for e in range(10)]
    for label, sh in (("shifts of subject 1", SH), ("shifts of the two subjects", JOINT), ("logged time", [0] * 10)):
        use = [e for e in range(10) if sh[e] is not None]
        val = np.array([max(pearson(P[e], centre[e], int(round(sh[e] * HZ)) + d) for d in (-5, 0, 5)) for e in use])
        noise = []
        for e in use:
            vs, ks = rng.choice([v for v in range(30) if v not in (e, 18, 19)], 150), rng.integers(-25000, 25000, 150)
            noise.append([max(pearson(P[e], centre[v], int(k) + d) for d in (-5, 0, 5)) for v, k in zip(vs, ks)])
        noise = np.array(noise)
        nul = np.array([noise[np.arange(len(use)), rng.integers(0, 150, len(use))].mean() for _ in range(20000)])
        print("(b,c) %s, Season 7 at %s: mean r %.4f, null %.4f +- %.4f, z %.1f, p %.5f" % (name, label, val.mean(), nul.mean(), nul.std(), (val.mean() - nul.mean()) / nul.std(), (1 + (nul >= val.mean()).sum()) / 20001), np.round(val, 3))
        out[f"{name} | {label}"] = {"r": val.tolist(), "z": float((val.mean() - nul.mean()) / nul.std()), "p": float((1 + (nul >= val.mean()).sum()) / 20001)}
json.dump(out, open(f"{HOME}/runs/cinebrain_v2/verify3.json", "w"), indent=1)
