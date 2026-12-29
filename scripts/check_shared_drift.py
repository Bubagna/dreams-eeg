"""H4: a slow drift shared by subjects 1 and 2 in season 7. Noise level from the same search with wrong videos."""
import os

import numpy as np

src = open("scripts/check_raw_audio.py").read().split('k = np.arange(-15 * FS')[0]
D = {}
for subj in ("sub01", "sub02"):
    os.environ["SUBJ"] = subj
    ns = {}
    exec(src, ns)
    for e in ns["S7"] + ns["S9"]:
        D[subj, e] = ns["z"](ns["fit"]([f for f in ns["S9"] if f != e], ns["S0"]) @ ns["lagged"](ns["X"][e], 0))
FS, T, Y, videos = ns["FS"], ns["T"], ns["Y"], ns["videos"]
t = np.arange(T) / FS
drifts, offsets = np.arange(-3, 3.01, 0.5), np.arange(-100, 401, 5)
fY = np.conj(np.fft.rfft(Y[videos]))


def search(e):
    """z[drift, video, offset], both subjects added"""
    out = []
    for d in drifts:
        tot = 0
        for s in ("sub01", "sub02"):
            c = np.fft.irfft(np.fft.rfft(np.interp(t * (1 + d / 1080), t, D[s, e], right=0)) * fY, n=T) / T
            tot = tot + c[:, offsets % T] / c.std() / np.sqrt(2)
        out.append(tot)
    return np.array(out)


res, noise = {}, []
for e in range(18):
    r = search(e)
    v = videos.index(e)
    i, j = np.unravel_index(r[:, v].argmax(), r[:, v].shape)
    res[e] = (r[:, v].max(), drifts[i], offsets[j] / FS, r[6, v].max())
    noise += list(np.delete(r, v, 1).max((0, 2)))
print(f"noise over {len(noise)} wrong pairs: median {np.median(noise):.1f}, 95th {np.percentile(noise, 95):.1f}, 99th {np.percentile(noise, 99):.1f}, max {max(noise):.1f}")
for e, (zz, d, o, z0) in res.items():
    print(f"{ns['EPISODES'][e]}: z {zz:.1f} with drift {d:+.1f} s, offset {o:+.2f} s; without drift z {z0:.1f}; {'above' if zz > np.percentile(noise, 99) else 'below'} the 99th percentile")
for e in (6, 14, 15):
    for name, a, b in (("first half", 0, T // 2), ("second half", T // 2, T)):
        y = np.zeros(T); y[a:b] = Y[e][a:b]
        tot = 0
        for s in ("sub01", "sub02"):
            c = np.fft.irfft(np.fft.rfft(D[s, e]) * np.conj(np.fft.rfft(y)), n=T)
            tot = tot + c / c.std() / np.sqrt(2)
        w = tot[np.arange(-100, 401) % T]
        print(f"{ns['EPISODES'][e]} {name}: z {w.max():.1f} at {(w.argmax() - 100) / FS:+.2f} s")
