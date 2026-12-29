"""Is the season 7 clip timeline shifted against what was shown? Uses the released fMRI, whose runs follow seasons 7 and 11.

One decoder per feature is fitted on half of the runs of both seasons and gives a lag for each held-out run. The same
video files were shown to every subject, so a timeline error in the season 7 clips would appear as a lag difference.
"""
import numpy as np
from scipy.signal import butter, sosfiltfilt

from common import SCRATCH

N, CUT, NPC, ALPHA, PAD = 1350, 50, 200, 0.1, 20
bp = butter(2, [0.01, 0.2], "band", fs=1.25, output="sos")
z = lambda x: (x - x.mean(0)) / (x.std(0) + 1e-6)
VID = list(range(10)) + list(range(20, 28))
Y = np.load(SCRATCH / "fmri_train.npy").reshape(18, N, -1)
X = np.stack([z(sosfiltfilt(bp, y, axis=0)[CUT:]).astype(np.float32) for y in Y])
flat = X.reshape(-1, X.shape[-1])[::3]
ev, V = np.linalg.eigh(flat @ flat.T)
P = X @ ((flat.T @ V[:, -NPC:]) / np.sqrt(ev[-NPC:]))
g = np.load(SCRATCH / "gray_frames.npy", mmap_mode="r").reshape(30, 270, 33, 64, 96)[VID][:, :, :32].astype(np.float32).reshape(18, 270 * 32, -1)
env = np.load(SCRATCH / "audio_env_50hz.npy").reshape(30, -1)[VID]
feats = {"frame change": (np.log1p(np.abs(np.diff(g, axis=1, prepend=g[:, :1])).mean(-1)), 8), "audio envelope": (env, 50)}
A = P[:, PAD: N - CUT - PAD]
tv = (np.arange(CUT + PAD, N - PAD) + 0.5) * 0.8
C = np.einsum("eti,etj->eij", A, A)
for name, (s, fs) in feats.items():
    k = np.ones(int(0.8 * fs)) / int(0.8 * fs)
    fine = np.stack([np.convolve(v, k, "same") for v in s])
    hp = butter(2, [0.01, 0.2], "band", fs=fs, output="sos")
    fine = sosfiltfilt(hp, fine, axis=1)
    at = lambda e, lag: z(np.interp(tv - lag, np.arange(fine.shape[1]) / fs, fine[e]))
    lags = np.arange(-10, 10.01, 0.1)
    best, rs = [], []
    for e in range(18):
        tr = [f for f in range(18) if f % 2 != e % 2]
        K = C[tr].sum(0)
        w = np.linalg.solve(K + ALPHA * np.trace(K) / NPC * np.eye(NPC), sum(A[f].T @ at(f, 0.0) for f in tr))
        r = np.array([np.corrcoef(A[e] @ w, at(e, l))[0, 1] for l in lags])
        best.append(lags[r.argmax()])
        rs.append(r.max())
    best = np.array(best)
    se = np.sqrt(best[:10].var(ddof=1) / 10 + best[10:].var(ddof=1) / 8)
    print(f"{name}: lags season 7 {np.round(best[:10], 1)}, season 11 {np.round(best[10:], 1)}; r {np.round(rs, 2)}")
    print(f"   season 7 minus season 11: mean {best[:10].mean() - best[10:].mean():+.2f} s (standard error {se:.2f}); medians {np.median(best[:10]):+.1f} and {np.median(best[10:]):+.1f}")
