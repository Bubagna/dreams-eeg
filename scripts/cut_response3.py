# WARNING (1 Jan 2027): target() places the cuts that fall after the end of a recording on the last sample, as one false event. This produced most of the small effect of docs/03-cinebrain-shot-cuts.md. The same line is in cut_response2.py. Checked in cinebrain_clock/cuts_edge.py; with the right times no cut falls after the end.
"""Exploratory, last step: in which frequency band does the EEG follow the sound, and does it follow the cuts in that band?

The sound control of cut_response2.py was weak above 1 Hz, while the audio check on 0.3-8 Hz works. Same decoder, data with
only the 0.5 Hz high-pass of raw_clean200.py. Usage: cut_response3.py RUN_DIR
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, resample_poly, sosfiltfilt

from common import SCRATCH
from cut_response import EP, SUBJ, cuts, env, start
from raw_clean200 import SCALP

FS, LAGS, ALPHA = 50, np.arange(26), 0.1
z = lambda x: (x - x.mean(-1, keepdims=True)) / (x.std(-1, keepdims=True) + 1e-9)
RAW = {(s, e): resample_poly(np.load(SCRATCH / f"raw200/{s}_{e}.npz")["obs"][SCALP].astype(float), 1, 4, axis=1) for s in SUBJ for e in EP}
GRID = np.arange(-1500, 1501, 5)


def target(kind, s, e, n):
    if kind == "envelope":
        return np.interp(np.arange(n) / FS - start(s, e), (np.arange(env.shape[1]) + 0.5) / 50, env[e - 1])
    ev = np.round((cuts[f"ep{e}"] + start(s, e)) * FS).astype(int).clip(0, n - 1)
    return gaussian_filter1d(np.bincount(ev, minlength=n).astype(float), 2)


if __name__ == "__main__":
    res = {}
    for band in ((0.5, 1), (1, 3), (3, 8), (0.5, 8)):
        sos = butter(2, band, "band", fs=FS, output="sos")
        X = {}
        for k, x in RAW.items():
            x = sosfiltfilt(sos, x, axis=1)
            X[k] = z(np.clip(x / (1.4826 * np.median(np.abs(x), 1, keepdims=True)), -4, 4))
        C = {k: (L := np.concatenate([np.roll(x, -j, 1) for j in LAGS])) @ L.T / L.shape[1] for k, x in X.items()}
        for kind in ("envelope", "cuts"):
            curves = []
            for s in SUBJ:
                n = X[s, 1].shape[1]
                xc = {e: np.fft.irfft(np.fft.rfft(X[s, e]) * np.conj(np.fft.rfft(z(sosfiltfilt(sos, target(kind, s, e, n))))), n=n) / n for e in EP}
                out = {e: [] for e in EP}
                inv = {}
                for e in EP:
                    A = np.mean([C[s, f] for f in EP if f != e], 0)
                    inv[e] = np.linalg.inv(A + ALPHA * np.trace(A) / len(A) * np.eye(len(A)))
                for g in GRID:
                    b = {e: xc[e][:, (g + LAGS) % n].T.ravel() for e in EP}
                    tot = sum(b.values())
                    for e in EP:
                        w = inv[e] @ (tot - b[e])
                        out[e].append(w @ b[e] / np.sqrt(w @ C[s, e] @ w))
                curves += list(out.values())
            c, far, i0 = np.array(curves), np.abs(GRID) > 200, len(GRID) // 2
            zz = lambda m: (m - m[far].mean()) / m[far].std()
            m = zz(c.mean(0))
            near = np.abs(GRID) <= 150
            b = int(np.where(near, m, -9).argmax())
            res[f"{band} {kind}"] = {"r0": float(c.mean(0)[i0]), "z0": float(m[i0]), "best_z": float(m[b]), "best_s": float(GRID[b] / FS)}
            print(f"{band[0]}-{band[1]} Hz {kind:9s} r at 0 s {c.mean(0)[i0]:+.4f} z {m[i0]:+.2f} (subjects {zz(c[:8].mean(0))[i0]:+.1f}, {zz(c[8:].mean(0))[i0]:+.1f}; episodes r>0 {(c[:, i0] > 0).sum()}/16) | "
                  f"best in +-3 s: z {m[b]:.2f} at {GRID[b] / FS:+.1f} s; largest beyond 4 s {m[far].max():.2f}", flush=True)
    json.dump(res, open(Path(sys.argv[1]) / "exploratory3.json", "w"), indent=1)
