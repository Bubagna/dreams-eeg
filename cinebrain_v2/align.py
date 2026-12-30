"""Alignment of the new EEG of sub-0001 with the audio of the films. See notes/cinebrain_new_files_protocol_2026-12-30.md.

Usage: align.py new|old   (which audio envelope)
"""
import json
import sys

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

from paths import DATA, EPISODES, FS, OLD, RUNS, T

WHICH = sys.argv[1]
LAGS, ALPHA, NDRAW = np.arange(26), 0.1, 10000
S7, S9, TEST = list(range(10)), list(range(10, 18)), [18, 19]
CAND = [v for v in range(30) if v not in TEST]
WIN = np.arange(-FS // 2, FS // 2 + 1)
rng = np.random.default_rng(20261230)
bp = butter(2, [0.3, 8], "band", fs=FS, output="sos")
z = lambda x: (x - x.mean(-1, keepdims=True)) / (x.std(-1, keepdims=True) + 1e-9)


def load_eeg(e):
    x = np.load(DATA / f"processed/EEG/sub-0001/run-{e + 1:02d}.npy").transpose(1, 0, 2).reshape(64, -1).astype(np.float64) * 1e6
    x = sosfiltfilt(bp, resample_poly(x - np.median(x, 1, keepdims=True), 1, 20, axis=1), axis=1)
    x -= np.median(x, 0)
    tr = x.reshape(64, -1, 40)
    x = (tr - np.median(tr, 1, keepdims=True)).reshape(64, -1)
    x /= 1.4826 * np.median(np.abs(x), 1, keepdims=True) + 1e-9
    return z(np.clip(x, -4, 4))


def lagged(x, s=0):
    return np.concatenate([np.roll(x, -(s + l), axis=1) for l in LAGS])


env = (np.load(RUNS / "audio_env_new_50hz.npy")[:, 6] if WHICH == "new" else np.load(OLD / "audio_env_50hz.npy")).reshape(30, T).astype(np.float64)
Y = z(sosfiltfilt(bp, env, axis=1))
FY = np.conj(np.fft.rfft(Y))
X = {e: load_eeg(e) for e in S7 + S9 + TEST}
Cxx = {e: (L := lagged(X[e])) @ L.T / T for e in S7 + S9}
XC = {e: np.fft.irfft(np.fft.rfft(X[e]) * FY[e], n=T) / T for e in S7 + S9}


def fit(group, s=0):
    A = np.mean([Cxx[e] for e in group], 0)
    b = np.mean([XC[e][:, (s + LAGS) % T].T.ravel() for e in group], 0)
    return np.linalg.solve(A + ALPHA * np.trace(A) / len(A) * np.eye(len(A)), b)


def curves(p, cand):
    c = np.fft.irfft(np.fft.rfft(z(p)) * FY[cand], n=T) / T
    return c / c.std()


def null_pooled(C, owns):
    """Every episode gets a wrong audio and a random shift of at least 20 s; same maximum in a window of the same length."""
    tot = np.zeros((NDRAW, len(WIN)))
    for c, o in zip(C, owns):
        v = rng.integers(0, len(c) - 1, NDRAW)
        v += v >= o
        s = rng.integers(20 * FS, T - 20 * FS, NDRAW)
        tot += c[v[:, None], (s[:, None] + WIN) % T]
    return (tot / np.sqrt(len(C))).max(1)


def null_single(c, o, starts):
    """Window maxima of all wrong audios at the given centres."""
    w = np.delete(c, o, 0)
    return np.concatenate([w[:, (s + WIN) % T].max(1) for s in starts])


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    q = np.maximum.accumulate(p[o] * (len(p) - np.arange(len(p))))
    r = np.empty(len(p))
    r[o] = np.minimum(q, 1)
    return r


def drifted(e_audio, d):
    """Envelope as it would appear in an EEG clock that has gained d seconds at the end of the episode."""
    t = np.arange(T)
    return np.interp(t / (1 + d / 1080), t, Y[e_audio])


def report(name, eps, dec, cand=CAND, wide=True):
    P = {e: z(dec(e) @ lagged(X[e])) for e in eps}
    C = {e: curves(P[e], cand) for e in eps}
    own = {e: cand.index(e) for e in eps}
    pooled = np.sum([C[e][own[e]] for e in eps], 0) / np.sqrt(len(eps))
    nul = null_pooled([C[e] for e in eps], [own[e] for e in eps])
    k15 = np.arange(-15 * FS, 15 * FS + 1)
    res = {"name": name, "pooled_z": float(pooled[WIN].max()), "pooled_lag_s": float(WIN[pooled[WIN].argmax()] / FS),
           "p": float((1 + (nul >= pooled[WIN].max()).sum()) / (1 + NDRAW)), "null_95_max": [float(np.percentile(nul, 95)), float(nul.max())],
           "pooled_15s_z": float(pooled[k15 % T].max()), "pooled_15s_lag_s": float(k15[pooled[k15 % T].argmax()] / FS), "episodes": []}
    centres = np.arange(20 * FS, T - 20 * FS, 5 * FS)
    for e in eps:
        c, o = C[e], own[e]
        m = c[:, WIN].max(1)
        n1 = null_single(c, o, centres)
        d = {"episode": EPISODES[e], "z": float(m[o]), "lag_s": float(WIN[c[o, WIN].argmax()] / FS), "r": float((P[e] * np.roll(Y[e], WIN[c[o, WIN].argmax()])).mean()),
             "rank": int((m > m[o]).sum()) + 1, "n_cand": len(cand), "best": EPISODES[cand[int(m.argmax())]], "best_other_z": float(np.delete(m, o).max()),
             "p": float((1 + (n1 >= m[o]).sum()) / (1 + len(n1)))}
        q = c[o, k15 % T]
        d["z_15s"], d["lag_15s"] = float(q.max()), float(k15[q.argmax()] / FS)
        v, j = np.unravel_index(c.argmax(), c.shape)
        d["all"] = [EPISODES[cand[v]], float(c[v, j]), float((j if j < T // 2 else j - T) / FS)]
        for h, sl in (("half1", slice(0, T // 2)), ("half2", slice(T // 2, T))):
            hp, n = z(P[e][sl]), T // 2
            hc = np.fft.irfft(np.fft.rfft(hp) * np.conj(np.fft.rfft(z(Y[cand][:, sl]))), n=n) / n
            hc /= hc.std()
            kk = np.arange(-2 * FS, 2 * FS + 1)
            d[h] = [float(hc[o, kk % n].max()), float(kk[hc[o, kk % n].argmax()] / FS)]
        # shift control: EEG delayed by 60 s
        cs = curves(np.roll(P[e], 60 * FS), cand)[o]
        kk = np.arange(-90 * FS, 90 * FS + 1)
        d["delayed60"] = [float(cs[WIN].max()), float(cs[(WIN + 60 * FS) % T].max())]
        res["episodes"].append(d)
    for d, q in zip(res["episodes"], holm([d["p"] for d in res["episodes"]])):
        d["p_holm"] = float(q)
    if wide:
        wide_search(res, eps, P, C, own, cand)
    print(f"\n== {name} | audio {WHICH} | pooled z {res['pooled_z']:.1f} at {res['pooled_lag_s']:+.2f} s, p {res['p']:.4f} (null 95% {res['null_95_max'][0]:.1f}, max {res['null_95_max'][1]:.1f}); "
          f"within 15 s: z {res['pooled_15s_z']:.1f} at {res['pooled_15s_lag_s']:+.2f} s; first {sum(d['rank'] == 1 for d in res['episodes'])}/{len(eps)}")
    for d in res["episodes"]:
        s = f"  {d['episode']}: z {d['z']:.1f} at {d['lag_s']:+.2f} s, r {d['r']:.3f}, rank {d['rank']}/{d['n_cand']} (best other {d['best_other_z']:.1f}), p {d['p']:.4f} holm {d['p_holm']:.4f} | "
        s += f"15 s: {d['z_15s']:.1f} at {d['lag_15s']:+.2f} | all: {d['all'][0]} {d['all'][1]:.1f} at {d['all'][2]:+.1f} | halves {d['half1'][0]:.1f}@{d['half1'][1]:+.2f} {d['half2'][0]:.1f}@{d['half2'][1]:+.2f} | EEG +60 s: {d['delayed60'][0]:.1f}, {d['delayed60'][1]:.1f}"
        if "drift" in d:
            s += f" | drift search z {d['drift']['z']:.1f} (drift {d['drift']['drift_s']:+.1f}, {d['drift']['lag_s']:+.2f} s) p {d['drift']['p']:.3f} | 15 s p {d['p_15s']:.3f} | any video p {d['p_all']:.3f}"
        print(s)
    sys.stdout.flush()
    return res


def wide_search(res, eps, P, C, own, cand):
    drifts = np.arange(-3, 3.01, 0.5)
    k10 = np.arange(-10 * FS, 10 * FS + 1)
    F = {d: np.conj(np.fft.rfft(z(np.stack([drifted(v, d) for v in cand])))) for d in drifts}
    k15 = np.arange(-15 * FS, 15 * FS + 1)
    for d, e in zip(res["episodes"], eps):
        o, fp = own[e], np.fft.rfft(P[e])
        S = np.stack([np.fft.irfft(fp * F[q], n=T) / T for q in drifts])
        S /= S[len(drifts) // 2].std()
        a = S[:, o][:, k10 % T]
        i, j = np.unravel_index(a.argmax(), a.shape)
        W = np.delete(S, o, 1)
        nul = np.concatenate([W[:, :, (k10 + s) % T].max((0, 2)) for s in range(0, T, 25 * FS)])
        d["drift"] = {"z": float(a.max()), "drift_s": float(drifts[i]), "lag_s": float(k10[j] / FS), "p": float((1 + (nul >= a.max()).sum()) / (1 + len(nul)))}
        w = np.delete(C[e], o, 0)
        nul = np.concatenate([w[:, (k15 + s) % T].max(1) for s in range(0, T, 35 * FS)])
        d["p_15s"] = float((1 + (nul >= d["z_15s"]).sum()) / (1 + len(nul)))
        n = []
        for _ in range(300):
            ph = np.exp(2j * np.pi * rng.random(len(fp)))
            ph[0] = ph[-1] = 1
            c = np.fft.irfft(fp * ph * FY[cand], n=T)
            n.append(c.max() / c.std())
        d["p_all"] = float((1 + (np.array(n) >= d["all"][1]).sum()) / 301)


out = [report("Season 9, decoder A", S9, lambda e: fit([f for f in S9 if f != e])),
       report("Season 7, decoder A", S7, lambda e: fit(S9)),
       report("Season 7, decoder B", S7, lambda e: fit([f for f in S7 if f != e])),
       report("Season 9, decoder fitted on Season 7", S9, lambda e: fit(S7), wide=False),
       report("S09E09-10, fixed check, decoder A", TEST, lambda e: fit(S9), cand=list(range(30)), wide=False)]

shifts = np.arange(-500, 501, 5)
scan = {}
for name, group in (("season 9", S9), ("season 7", S7)):
    inv = {}
    for e in group:
        A = np.mean([Cxx[f] for f in group if f != e], 0)
        inv[e] = np.linalg.inv(A + ALPHA * np.trace(A) / len(A) * np.eye(len(A)))
    r = []
    for s in shifts:
        b = {f: XC[f][:, (s + LAGS) % T].T.ravel() for f in group}
        tot = sum(b.values())
        r.append(np.mean([(w := inv[e] @ (tot - b[e])) @ b[e] / np.sqrt(w @ Cxx[e] @ w) for e in group]))
    r = np.array(r)
    far = np.abs(shifts - shifts[r.argmax()]) > 2 * FS
    scan[name] = {"best_s": float(shifts[r.argmax()] / FS), "r": float(r.max()), "z": float((r.max() - r[far].mean()) / r[far].std()), "next_r": float(r[far].max()), "r_at_0": float(r[shifts == 0][0]), "curve": r.tolist()}
    print(f"== {name}, own decoder refitted at each shift, +-10 s: best {scan[name]['best_s']:+.1f} s, r {scan[name]['r']:.4f}, z {scan[name]['z']:.1f}; next best outside 2 s r {scan[name]['next_r']:.4f}; r at 0 s {scan[name]['r_at_0']:.4f}")
json.dump({"audio": WHICH, "reports": out, "scan": scan}, open(RUNS / f"align_{WHICH}.json", "w"), indent=1)
