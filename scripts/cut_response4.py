"""Exploratory: is the weak trace of the cuts at 0.5-8 Hz (cut_response3.py) independent of the sound, and where does it sit?

The sound (envelope and its rises, -0.5 to 1 s) is regressed out of the EEG of each episode before decoding. Null: the same decoder
with all cuts moved by the same amount, over the whole episode in 1 s steps. Usage: cut_response4.py RUN_DIR
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt

from cut_plan import PLAN
from cut_response import EP, SUBJ, pos
from cut_response3 import ALPHA, FS, LAGS, RAW, target, z

sos = butter(2, (0.5, 8), "band", fs=FS, output="sos")
n = 54000
f = lambda v: z(sosfiltfilt(sos, v))
occ, y0 = np.array(PLAN["occipital"]) - 1, pos[:60, 1]
sets = {"all 60": np.arange(60), "occipital 6": occ, "posterior half (y < 0)": np.flatnonzero(y0 < 0), "anterior half (y > 0)": np.flatnonzero(y0 > 0), "frontal (y > 60 mm)": np.flatnonzero(y0 > 60)}
X, XR, T = {}, {}, {}
for (s, e), x in RAW.items():
    x = sosfiltfilt(sos, x, axis=1)
    x = z(np.clip(x / (1.4826 * np.median(np.abs(x), 1, keepdims=True)), -4, 4))
    v = target("envelope", s, e, n)
    r = np.maximum(np.gradient(v), 0)
    S = np.concatenate([np.stack([np.roll(f(u), k) for k in range(-25, 51, 2)]) for u in (v, r)])
    X[s, e] = x
    XR[s, e] = x - np.linalg.solve(S @ S.T + 1e-3 * n * np.eye(len(S)), S @ x.T).T @ S
    T[s, e] = {"cuts": f(target("cuts", s, e, n)), "envelope": f(v)}
near = np.arange(-150, 151, 5)
far = np.arange(500, n - 500, FS)
res = {}


def decode(name, D, kind, ch, subjects=SUBJ):
    curves, nul = [], []
    for s in subjects:
        C, xc = {}, {}
        for e in EP:
            x = D[s, e][ch]
            L = np.concatenate([np.roll(x, -j, 1) for j in LAGS])
            C[e] = L @ L.T / n
            xc[e] = np.fft.irfft(np.fft.rfft(x) * np.conj(np.fft.rfft(T[s, e][kind])), n=n) / n
        A = {e: np.mean([C[g] for g in EP if g != e], 0) for e in EP}
        inv = {e: np.linalg.inv(a + ALPHA * np.trace(a) / len(a) * np.eye(len(a))) for e, a in A.items()}
        for grid, store in ((near, curves), (far, nul)):
            B = {e: np.stack([xc[e][:, (g + LAGS) % n].T.ravel() for g in grid]) for e in EP}
            tot = sum(B.values())
            for e in EP:
                W = (tot - B[e]) @ inv[e]
                store.append((W * B[e]).sum(1) / np.sqrt(np.einsum("gi,ij,gj->g", W, C[e], W)))
    c, q = np.array(curves), np.array(nul).mean(0)
    m, i0 = c.mean(0), len(near) // 2
    p0 = (1 + (q >= m[i0]).sum()) / (1 + len(q))
    res[name] = {"r0": float(m[i0]), "z0": float((m[i0] - q.mean()) / q.std()), "p0": float(p0), "positive": int((c[:, i0] > 0).sum()), "best_z": float((m.max() - q.mean()) / q.std()), "best_s": float(near[m.argmax()] / FS)}
    print(f"{name:52s} r {m[i0]:+.4f} z {res[name]['z0']:+.2f} p {p0:.4f} episodes r>0 {res[name]['positive']}/{len(c)} | best z {res[name]['best_z']:.2f} at {res[name]['best_s']:+.1f} s", flush=True)


decode("cuts, sound left in, all 60", X, "cuts", sets["all 60"])
for k, ch in sets.items():
    decode(f"cuts, sound removed, {k}", XR, "cuts", ch)
for s in SUBJ:
    decode(f"cuts, sound removed, all 60, {s}", XR, "cuts", sets["all 60"], (s,))
for k, ch in sets.items():
    decode(f"envelope, {k}", X, "envelope", ch)
decode("envelope after its own removal (check)", XR, "envelope", sets["all 60"])
json.dump(res, open(Path(sys.argv[1]) / "exploratory4.json", "w"), indent=1)
