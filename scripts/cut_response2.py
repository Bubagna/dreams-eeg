"""Exploratory follow-up of cut_response.py, written after its result was known.

Reasons: (1) the primary statistic misses a sharp response if the film start is wrong by about 0.1 s in some episodes; (2) its sound
control had an empty electrode group; (3) the pictures could be out of step with the sound that was used to check the timing.
A. response power that repeats between interleaved quarters of the cuts of the SAME episode: immune to errors of the start time.
B. linear decoder of the cuts from all electrodes, fitted on the other episodes, as in the audio check.
Both are scanned over -3 to 3 s with a p-value corrected for the scan, on cuts, on sound rises (known to work or not) and on
artificial responses. Usage: cut_response2.py RUN_DIR
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, resample_poly, sosfiltfilt

from common import SCRATCH
from cut_response import AUD_L, BASE, CUT_L, EP, FS, OCC, SUBJ, WIN, audio, bp, cuts, env, impulses, load, onsets, pos, start, waveform
from raw_clean200 import SCALP

run, res = Path(sys.argv[1]), {}
rng = np.random.default_rng(1)
gain = {(r["subj"], r["ep"]): r["gain"] for r in json.load(open(SCRATCH / "raw200/quality.json"))}
FC = np.flatnonzero((np.abs(pos[:, 0]) < 45) & (pos[:, 1] > 0) & (pos[:, 1] < 60) & (pos[:, 2] > 70) & (np.arange(64) < 60))
print("fronto-central electrodes", (FC + 1).tolist())
DATA = {(s, e): load(s, e) for s in SUBJ for e in EP}
SCAN = np.arange(-300, 301, 5)
K = 4


def artificial(s, e, amp, off, kind="P1-N1"):
    """EEG of the episode, moved in time by a random 60-500 s so that its own response is destroyed, plus a known response."""
    y, good = DATA[s, e]
    n = y.shape[1]
    y = np.roll(y, rng.integers(6000, 50000), axis=1)
    c = cuts[f"ep{e}"] + start(s, e)
    t = np.round((c + rng.uniform(-0.0625, 0.0625, len(c)) + rng.normal(0, off)) * 1000).astype(int)
    x = np.zeros(n * 10)
    np.add.at(x, t[(t > 0) & (t < n * 10)], 1)
    x = sosfiltfilt(bp, resample_poly(np.convolve(x, waveform(kind, np.arange(-200, 800) / 1000))[200:200 + n * 10], 1, 10))
    a = np.zeros((64, n))
    a[OCC] = amp * gain[s, e] * x
    return y + a - a[SCALP].mean(0), good


def split_power(y, good, folds, others, ch):
    """Power shared by the quarters, for every circular shift of a grid (0.05 s); index 0 = true timing."""
    n = y.shape[1]
    regs, lags = [f - f.mean() for f in folds] + others, [CUT_L] * K + [AUD_L] * len(others)
    D = np.concatenate([np.stack([np.roll(r, l) for l in L]) for r, L in zip(regs, lags)])
    G = D @ D.T
    M = np.linalg.inv(G + np.diag(np.r_[np.full(K * len(CUT_L), 1e-6), np.full(len(G) - K * len(CUT_L), 1e-2)]) * np.diag(G))[:K * len(CUT_L)]
    O = D[K * len(CUT_L):]
    y = y[ch]
    y = y - np.linalg.solve(O @ O.T + 1e-2 * np.diag(np.diag(O @ O.T)), O @ y.T).T @ O
    fy = np.fft.rfft(y)
    xc = [np.fft.irfft(fy * np.conj(np.fft.rfft(r)), n=n) for r in regs]
    out = []
    for s in range(0, n, 5):
        b = (np.concatenate([x[:, (L + s) % n] for x, L in zip(xc, lags)], 1) @ M.T / good).reshape(len(ch), K, len(CUT_L))
        b = (b - b[..., BASE].mean(-1, keepdims=True))[..., WIN]
        out.append(((b.sum(1) ** 2).sum() - (b ** 2).sum()) / (K * (K - 1) * len(ch) * b.shape[-1]))
    return np.array(out)


def scan_report(name, curves, n_draw=5000):
    """curves: list over episodes of values on the 0.05 s circular grid. Precision-weighted mean, scan-corrected p."""
    k = SCAN // 5
    far = [c[200:-200] for c in curves]
    w = np.array([1 / f.var() for f in far])
    mu = np.array([f.mean() for f in far])
    comb = lambda v: (w[:, None] * (v - mu[:, None])).sum(0) / np.sqrt(w.sum())
    obs = comb(np.stack([c[k] for c in curves]))
    null0, nmax = np.zeros(n_draw), np.zeros(n_draw)
    for d in range(n_draw):
        v = comb(np.stack([c[(k + rng.integers(260, len(c) - 260)) % len(c)] for c in curves]))
        null0[d], nmax[d] = v[len(k) // 2], v.max()
    i0, b = len(k) // 2, int(obs.argmax())
    r = {"z0": float(obs[i0]), "p0": float((1 + (null0 >= obs[i0]).sum()) / (1 + n_draw)), "power0_uv2": float((w * [c[0] for c in curves]).sum() / w.sum()),
         "best_z": float(obs[b]), "best_shift_s": float(SCAN[b] / FS), "p_scan": float((1 + (nmax >= obs[b]).sum()) / (1 + n_draw)), "curve": obs.round(2).tolist()}
    print(f"{name:46s} at 0 s: z {r['z0']:+.2f} p {r['p0']:.4f} | best in +-3 s: z {r['best_z']:.2f} at {r['best_shift_s']:+.2f} s, corrected p {r['p_scan']:.4f}", flush=True)
    return r


def quarters(t, n):
    return [impulses(t[k::K], n) for k in range(K)]


print("== A. repeats between quarters of the cuts of the same episode")


def run_A(name, data, events, ch, others="audio"):
    cur = {}
    for s in SUBJ:
        for e in EP:
            y, good = data(s, e)
            t0, n = start(s, e), y.shape[1]
            c = impulses(cuts[f"ep{e}"] + t0, n)
            cur[s, e] = split_power(y, good, quarters(events(e) + t0, n), audio(e, t0, n) if others == "audio" else [c - c.mean()], ch)
    r = {"both": scan_report(name, list(cur.values()))}
    if data is REAL:
        for s in SUBJ:
            r[s] = scan_report(f"   {s}", [v for (q, _), v in cur.items() if q == s])
    return r


REAL = lambda s, e: DATA[s, e]
cut_t, snd_t = lambda e: cuts[f"ep{e}"], lambda e: onsets(e, len(cuts[f"ep{e}"]))
res["A cuts occipital"] = run_A("cuts, occipital", REAL, cut_t, OCC)
res["A cuts scalp"] = run_A("cuts, whole scalp", REAL, cut_t, SCALP)
res["A sound frontocentral"] = run_A("sound rises, fronto-central", REAL, snd_t, FC, "cuts")
res["A sound scalp"] = run_A("sound rises, whole scalp", REAL, snd_t, SCALP, "cuts")
for kind in ("P1-N1", "slow 200 ms"):
    for a in (1, 1.5, 2, 3, 4):
        res[f"A artificial {kind} {a}"] = [run_A(f"artificial {kind} {a} uV, start error 0.1 s, run {i}", lambda s, e: artificial(s, e, a, 0.1, kind), cut_t, OCC) for i in range(3)]

print("== B. linear decoder from all electrodes, leave-one-episode-out within subject")
F2, LAGS, ALPHA = 50, np.arange(26), 0.1
b8 = butter(2, [0.5, 8], "band", fs=F2, output="sos")
zs = lambda x: (x - x.mean(-1, keepdims=True)) / (x.std(-1, keepdims=True) + 1e-9)


def target(kind, s, e, n):
    """Time course at 50 Hz on the EEG clock."""
    t0 = start(s, e)
    if kind == "envelope":
        v = np.interp(np.arange(n) / F2 - t0, (np.arange(env.shape[1]) + 0.5) / 50, env[e - 1])
    else:
        ev = (cut_t if kind == "cuts" else snd_t)(e) + t0
        v = gaussian_filter1d(np.bincount(np.round(ev * F2).astype(int).clip(0, n - 1), minlength=n).astype(float), 2)
    return zs(sosfiltfilt(b8, v))


def run_B(name, data, kind):
    grid, curves = np.arange(-1500, 1501, 5), []  # 50 Hz samples, 0.1 s steps
    for s in SUBJ:
        X, Y = {}, {}
        for e in EP:
            x = resample_poly(data(s, e)[0], 1, 2, axis=1)
            x = sosfiltfilt(b8, x, axis=1)
            X[e] = zs(np.clip(x / (1.4826 * np.median(np.abs(x), 1, keepdims=True) + 1e-9), -4, 4))
            Y[e] = target(kind, s, e, x.shape[1])
        C = {e: (L := np.concatenate([np.roll(X[e], -k, 1) for k in LAGS])) @ L.T / L.shape[1] for e in EP}
        xc = {e: np.fft.irfft(np.fft.rfft(X[e]) * np.conj(np.fft.rfft(Y[e])), n=X[e].shape[1]) / X[e].shape[1] for e in EP}
        inv = {}
        for e in EP:
            A = np.mean([C[f] for f in EP if f != e], 0)
            inv[e] = np.linalg.inv(A + ALPHA * np.trace(A) / len(A) * np.eye(len(A)))
        out = {e: [] for e in EP}
        for g in grid:
            b = {e: xc[e][:, (g + LAGS) % xc[e].shape[1]].T.ravel() for e in EP}
            tot = sum(b.values())
            for e in EP:
                w = inv[e] @ (tot - b[e])
                out[e].append(w @ b[e] / np.sqrt(w @ C[e] @ w))
        curves += [np.array(v) for v in out.values()]
    c = np.array(curves)
    m, far = c.mean(0), np.abs(grid) > 200
    zc = (m - m[far].mean()) / m[far].std()
    near = np.abs(grid) <= 150
    b = int(np.where(near, zc, -9).argmax())
    blocks = [zc[far][i:i + near.sum()].max() for i in range(0, far.sum() - near.sum(), 5)]
    zsub = [float((v[grid == 0][0] - v[far].mean()) / v[far].std()) for v in (c[:8].mean(0), c[8:].mean(0))]
    r = {"r0": float(m[grid == 0][0]), "z0": float(zc[grid == 0][0]), "z0_subjects": zsub, "best_z": float(zc[b]), "best_shift_s": float(grid[b] / F2), "max_z_elsewhere": float(max(blocks)),
         "curve": zc[near].round(2).tolist()}
    print(f"{name:46s} at 0 s: r {r['r0']:+.4f} z {r['z0']:+.2f} (subjects {zsub[0]:+.1f}, {zsub[1]:+.1f}) | best in +-3 s: z {r['best_z']:.2f} at {r['best_shift_s']:+.1f} s; largest z beyond 4 s {r['max_z_elsewhere']:.2f}", flush=True)
    return r


res["B envelope"] = run_B("sound envelope", REAL, "envelope")
res["B sound"] = run_B("sound rises", REAL, "sound")
res["B cuts"] = run_B("cuts", REAL, "cuts")
for kind in ("P1-N1", "slow 200 ms"):
    for a in (0, 0.5, 1, 1.5, 2, 3):
        res[f"B artificial {kind} {a}"] = [run_B(f"artificial {kind} {a} uV, start error 0.1 s, run {i}", lambda s, e: artificial(s, e, a, 0.1, kind), "cuts") for i in range(3)]
json.dump(res, open(run / "exploratory2.json", "w"), indent=1)
