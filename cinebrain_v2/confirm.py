"""Confirmation on subject 2 of the Season 7 shifts seen in subject 1, and picture against sound. Plan in the protocol log."""
import csv
import json
import sys

import numpy as np
from huggingface_hub import hf_hub_download
from scipy.signal import resample_poly, sosfiltfilt

src = open("explore.py").read().split("res = {}")[0]
exec(src)
from paths import REPO, REV

SHIFT = dict(zip(S7, [1.16, 1.32, 2.24, 1.92, 0.92, -0.92, 1.44, 1.76, 2.08, -0.20]))
LAG = WINDOWS["-0.4 to 1.0"]
C9 = [e for e in S9 if e != 11]
out = {}


def raw_subject(s, e):
    p = hf_hub_download(REPO, f"rawdata/behavior/sub-000{s}/run-{e + 1:02d}.csv", revision=REV, repo_type="dataset", local_dir=DATA)
    t = float(list(csv.DictReader(open(p, encoding="utf-8-sig")))[0]["videoStartTime"])
    d = "raw50" if s == 1 else f"raw50_sub0{s}"
    x = np.load(OLD / f"{d}/sub0{s}_{EPISODES[e][1:3]}{EPISODES[e][4:6]}.npy").astype(float)[:, round(50 * t):]
    return t, finish(np.pad(x[:, :54000], ((0, 0), (0, max(0, 54000 - x.shape[1])))))


def at_shifts(C, shifts, u):
    return sum(c[CAND.index(e)][(round(s * FS) + u) % T] for c, e, s in zip(C, S7, shifts)) / np.sqrt(len(C))


def count(C, own=True, draws=0):
    f = lambda q: 0.7 <= K15[q.argmax()] / FS <= 2.5
    if own:
        return sum(f(c[CAND.index(e), K15 % T]) for c, e in zip(C, S7))
    p = [np.mean([f(w[(K15 + s) % T]) for w in np.delete(c, CAND.index(e), 0) for s in range(0, T, 31 * FS)]) for c, e in zip(C, S7)]
    return (rng.random((draws, len(p))) < np.array(p)).sum(1), p


curves, times = {}, {}
for s in (1, 2):
    X = {}
    for e in S7 + S9:
        times[(s, e)], X[e] = raw_subject(s, e)
    print("subject", s, "csv start times", [times[(s, e)] for e in S7 + S9])
    S = Season(X, LAG, stim["centre"])
    fitset = C9 if s == 2 else S9
    K9 = [S.curves(e, S.fit([f for f in fitset if f != e])) for e in fitset]
    w = S.fit(fitset)
    K7 = [S.curves(e, w) for e in S7]
    curves[s] = {**dict(zip(fitset, K9)), **dict(zip(S7, K7))}
    d = out[f"subject {s}"] = {"season 9": pooled_test(K9, fitset, NOM), "season 7 nominal": pooled_test(K7, S7, NOM), "season 7 15s": pooled_test(K7, S7, K15), "episodes": singles(K9, fitset) + singles(K7, S7)}
    print(f"\n== subject {s}, raw EEG, centre channel | Season 9 {d['season 9']} | Season 7 nominal {d['season 7 nominal']} | 15 s {d['season 7 15s']}")
    for q in d["episodes"]:
        print("   ", q["episode"], "nominal", q["nominal"], "rank", q["rank"], "| 15 s", q["15s"])
    n = count(K7)
    nul, p = count(K7, False, 200000)
    d["C2"] = {"count": int(n), "chance_per_episode": float(np.mean(p)), "p": float((1 + (nul >= n).sum()) / 200001)}
    print("   best shift between 0.7 and 2.5 s:", d["C2"], "" if s == 2 else "(the pattern was found here: not a test)")

u = np.arange(-round(0.3 * FS), round(0.3 * FS) + 1)
K7 = [curves[2][e] for e in S7]
v = at_shifts(K7, [SHIFT[e] for e in S7], u)
m = []
for _ in range(20000):
    q = 0
    for c, e in zip(K7, S7):
        k = rng.integers(0, len(CAND) - 1)
        k += k >= CAND.index(e)
        q = q + c[k, (rng.choice(NC) + u) % T]
    m.append((q / np.sqrt(10)).max())
out["C1"] = {"z": float(v.max()), "offset_s": float(u[v.argmax()] / FS), "p": float((1 + (np.array(m) >= v.max()).sum()) / 20001)}
base = np.array([SHIFT[e] for e in S7])
perm = np.array([at_shifts(K7, base[rng.permutation(10)], u).max() for _ in range(20000)])
out["C3"] = {"z": float(v.max()), "permuted_median": float(np.median(perm)), "p": float((1 + (perm >= v.max()).sum()) / 20001)}
print("\nC1", out["C1"], "\nC3", out["C3"])

print("\n== two subjects added (description)")
out["joint"] = []
for e in S7 + C9:
    c = (curves[1][e] + curves[2][e]) / np.sqrt(2)
    o = CAND.index(e)
    q, nul = c[o, K15 % T], np.concatenate([np.delete(c, o, 0)[:, (K15 + s) % T].max(1) for s in range(0, T, 31 * FS)])
    d = {"episode": EPISODES[e], "z": float(q.max()), "lag_s": float(K15[q.argmax()] / FS), "p": float((1 + (nul >= q.max()).sum()) / (1 + len(nul))),
         "z1": float(curves[1][e][o, K15[q.argmax()] % T]), "z2": float(curves[2][e][o, K15[q.argmax()] % T])}
    far = np.abs(K15 - K15[q.argmax()]) > FS
    d["next"] = float(q[far].max())
    out["joint"].append(d)
    print("  ", {k: (round(x, 4) if isinstance(x, float) else x) for k, x in d.items()})

print("\n== picture against sound (no EEG); shift > 0: the sound clip is early with respect to the picture")
g = np.load(OLD / "gray_frames.npy", mmap_mode="r")
print("frames", g.shape)
F8, TV = 8, 270 * 32
from scipy.signal import butter as _b
bv = _b(2, [0.2, 3.5], "band", fs=F8, output="sos")
V, A = {}, {}
for e in range(20):
    x = np.asarray(g[e * 270:(e + 1) * 270, :32]).astype(np.float32).reshape(TV, g.shape[2], -1) if g.ndim == 4 else None
    h, w = x.shape[1] // 8, x.shape[2] // 12
    d = np.abs(np.diff(x, axis=0, prepend=x[:1]))[:, : 8 * h, : 12 * w].reshape(TV, 8, h, 12, w).mean((2, 4)).reshape(TV, 96)
    f = np.log1p(d).T
    V[e] = z(np.clip(z(sosfiltfilt(bv, f, axis=1)), -4, 4))
    a = np.interp((np.arange(TV) + 0.5) / F8, (np.arange(54000) + 0.5) / 50, np.convolve(ENV[e * 270:(e + 1) * 270, 2].ravel(), np.ones(6) / 6, "same"))
    A[e] = z(sosfiltfilt(bv, a))
R = {e: np.concatenate([np.roll(V[e], -l, axis=1) for l in range(-4, 5)]) for e in V}
Cv, bvv = {e: R[e] @ R[e].T / TV for e in V}, {e: R[e] @ A[e] / TV for e in V}


def vfit(group):
    M = np.mean([Cv[e] for e in group], 0)
    return np.linalg.solve(M + 0.1 * np.trace(M) / len(M) * np.eye(len(M)), np.mean([bvv[e] for e in group], 0))


kk, FA = np.arange(-15 * F8, 15 * F8 + 1), np.conj(np.fft.rfft(np.stack([A[e] for e in range(20)])))
vis = {}
for e in range(20):
    c = np.fft.irfft(np.fft.rfft(z(vfit([f for f in range(10, 20) if f != e]) @ R[e])) * FA, n=TV) / TV
    vis[e] = c / c.std()
for name, eps in (("Season 9", range(10, 20)), ("Season 7", range(10))):
    q = np.sum([vis[e][e, kk % TV] for e in eps], 0) / np.sqrt(10)
    print(f"  {name}: pooled z {q.max():.1f} at {kk[q.argmax()] / F8:+.2f} s; at 0 s {q[kk == 0][0]:.1f}")
    out[f"picture-sound {name}"] = {"z": float(q.max()), "lag_s": float(kk[q.argmax()] / F8), "z0": float(q[kk == 0][0]), "episodes": []}
    for e in eps:
        r = vis[e][e, kk % TV]
        w = np.delete(vis[e], e, 0)
        nul = np.concatenate([w[:, (kk + s) % TV].max(1) for s in range(0, TV, 31 * F8)])
        t = {"episode": EPISODES[e], "z": float(r.max()), "lag_s": float(kk[r.argmax()] / F8), "p": float((1 + (nul >= r.max()).sum()) / (1 + len(nul))), "z0": float(r[kk == 0][0])}
        out[f"picture-sound {name}"]["episodes"].append(t)
        print("    ", {k: (round(x, 4) if isinstance(x, float) else x) for k, x in t.items()})
q = lambda sh: float(np.max(sum(vis[e][e, (round(s * F8) + np.arange(-2, 3)) % TV] for e, s in zip(S7, sh)) / np.sqrt(10)))
v = q(base)
pm = np.array([q(base[rng.permutation(10)]) for _ in range(5000)])
out["picture-sound at EEG shifts"] = {"z": v, "z_at_zero": q(np.zeros(10)), "p_vs_permuted": float((1 + (pm >= v).sum()) / 5001)}
print("  Season 7 at the shifts seen in the EEG of subject 1:", out["picture-sound at EEG shifts"])
json.dump(out, open(RUNS / "confirm.json", "w"), indent=1)
np.savez(RUNS / "confirm_curves.npz", k=K15 / FS, **{f"s{s}_{EPISODES[e]}": c[CAND.index(e), K15 % T] for s in curves for e, c in curves[s].items()}, **{f"vis_{EPISODES[e]}": vis[e][e, kk % TV] for e in vis}, kv=kk / F8)
