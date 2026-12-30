"""Second computation, with other code, of (a) the picture clock, (b) the Season 7 shifts in subject 2, (c) the new files at those shifts."""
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

# (a) opening titles: straight line of picture time against sound time
th = json.load(open(f"{HOME}/runs/cinebrain_v2/theme.json"))["S09E04"]
p = np.array([[th[f"S09E{i:02d}"][4], th[f"S09E{i:02d}"][5]] for i in range(1, 11)])
sl, ic = np.polyfit(p[:, 0], p[:, 1], 1)
print("(a) titles, Season 9: picture clip time = %.5f x sound time %+.2f s, residual %.3f s; 4 / (95 / 23.976) = %.5f" % (sl, ic, np.std(p[:, 1] - sl * p[:, 0] - ic), 4 * 24000 / 1001 / 95))
out["title_slope"] = float(sl)
# total motion, one number per step, against loudness: plain correlation, no model
g = np.load(f"{HOME}/scratch/gray_frames.npy", mmap_mode="r")
mot = np.stack([np.abs(np.diff(np.asarray(g[e * 270:(e + 1) * 270, :32, ::2, ::2]).astype(np.float32), axis=1)).mean((2, 3)) for e in range(30)])
tt = np.arange(0, 1068, 0.125)
hp = lambda v: v - np.convolve(v, np.ones(41) / 41, "same")
for n in (94, 95, 96, 97):
    r = np.zeros(161)
    for e in range(30):
        film = (np.arange(270)[:, None] * n + 3 * np.arange(31) + 1.5).ravel() * 1001 / 24000
        o = np.argsort(film)
        m = hp(np.interp(tt, film[o], np.log1p(mot[e]).ravel()[o]))
        a = hp(np.interp(tt, (np.arange(N) + 0.5) / HZ, np.convolve(ENV[e * 270:(e + 1) * 270, 2].ravel(), np.ones(6) / 6, "same")))
        r += [np.corrcoef(m[80:-80], a[80 - k: len(a) - 80 - k])[0, 1] for k in range(-80, 81)]
    r /= 30
    s = r[np.abs(np.arange(-80, 81)) > 16].std()
    print("(a) total motion against loudness, 30 episodes, %d frames: r at 0 s %.4f, spread elsewhere %.4f, extreme at %+.3f s" % (n, r[80], s, (np.abs(r).argmax() - 80) / 8))
    out[f"motion_{n}"] = [float(r[80]), float(s)]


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
for name, load, train in (("subject 2, raw EEG", lambda e: raw(2, e), [10] + list(range(12, 18))), ("subject 1, new files", lambda e: brain(e + 1), list(range(10, 18)))):
    Gm = Hm = 0
    for e in train:
        M = rows(load(e))
        Gm, Hm = Gm + M.T @ M, Hm + M.T @ centre[e][: N - D]
    w = np.linalg.solve(Gm + 0.1 * np.mean(np.diag(Gm)) * np.eye(len(Gm)), Hm)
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
    # halves at the joint shifts
    for h, sl in (("first half", slice(0, 27000)), ("second half", slice(27000, N - 200))):
        cv = []
        for e in range(10):
            if JOINT[e] is None:
                continue
            c = [np.corrcoef(P[e][sl.start + max(0, k): sl.stop + min(0, k)], centre[e][sl.start + max(0, -k) * 0 + max(0, k) - k: sl.stop + min(0, k) - k])[0, 1] if sl.start + max(0, k) - k >= 0 else np.nan
                 for k in range(int(JOINT[e] * HZ) - 50, int(JOINT[e] * HZ) + 51)]
            cv.append(c)
        m = np.nanmean(cv, 0)
        print("   ", name, h, "mean curve peaks at %+.2f s from the shift, r %.4f" % ((np.nanargmax(m) - 50) / HZ, np.nanmax(m)))
        out[f"{name} | {h}"] = [float((np.nanargmax(m) - 50) / HZ), float(np.nanmax(m))]
json.dump(out, open(f"{HOME}/runs/cinebrain_v2/verify2.json", "w"), indent=1)
