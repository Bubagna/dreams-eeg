"""Test the EEG-to-clip mapping: decode simple stimulus features from the EEG on held-out training episodes.

A ridge decoder predicts the stimulus at time t from EEG at t + shift + [0, 400] ms. If the mapping is right the
held-out correlation peaks at shift ~ 0 and only for the assumed episode/clip pairing. Test episodes are never read.

Usage: check_alignment.py LOW HIGH "EEG_EPISODES" "VIDEO_EPISODES", for example 1 12 0-9,10-17 0-9,20-27
"""
import sys

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

from common import CLIPS_PER_EP, N_TRAIN_EP, SCRATCH, SEG_PER_EP

FS, LAGS, ALPHA = 50, np.arange(0, 21), 0.1
T = CLIPS_PER_EP * 4 * FS
np.set_printoptions(linewidth=200)
rng = np.random.default_rng(0)
BAND = [float(v) for v in sys.argv[1:3]]
span = lambda t: [i for p in t.split(",") for i in range(int(p.split("-")[0]), int(p.split("-")[1]) + 1)]
EEG_EP, VID_EP = span(sys.argv[3]), span(sys.argv[4])
assert len(EEG_EP) == len(VID_EP) and max(EEG_EP) < N_TRAIN_EP and not {18, 19} & set(VID_EP)
N_USED = len(EEG_EP)
print("\n#### band", BAND, "EEG episodes", sys.argv[3], "videos", sys.argv[4])
hp = butter(2, BAND, "band", fs=FS, output="sos")
z = lambda x: (x - x.mean(-1, keepdims=True)) / (x.std(-1, keepdims=True) + 1e-9)


def load_eeg(e):
    raw = np.load(SCRATCH / "eeg_1000hz_uv.npy", mmap_mode="r")[e * SEG_PER_EP:(e + 1) * SEG_PER_EP]
    x = raw.transpose(1, 0, 2).reshape(64, -1).astype(np.float64)
    x = z(sosfiltfilt(hp, resample_poly(x - np.median(x, 1, keepdims=True), 1, 20, axis=1), axis=1))
    x -= np.median(x, 0)
    tr = x.reshape(64, -1, 40)
    x = (tr - np.median(tr, 1, keepdims=True)).reshape(64, -1)
    x /= 1.4826 * np.median(np.abs(x), 1, keepdims=True) + 1e-9
    return z(np.clip(x, -4, 4))


def load_stimuli():
    n, sel = N_USED, lambda x: x.reshape(30, CLIPS_PER_EP, *x.shape[1:])[VID_EP]
    out = {}
    g = sel(np.load(SCRATCH / "gray_frames.npy", mmap_mode="r"))[:, :, :32].astype(np.float32)
    # 33 frames per clip at 8 fps: the last one falls on the next clip's first
    nf = 32
    g = g.reshape(n, CLIPS_PER_EP * nf, -1)
    t_new, t_old = (np.arange(T) + 0.5) / FS, np.arange(CLIPS_PER_EP * nf) / 8
    change = np.log1p(np.abs(np.diff(g, axis=1, prepend=g[:, :1])).mean(-1))
    out["frame change"] = np.stack([np.interp(t_new, t_old, c) for c in change])
    out["luminance"] = np.stack([np.interp(t_new, t_old, c) for c in g.mean(-1)])
    p = SCRATCH / "audio_env_50hz.npy"
    if p.exists():
        out["audio envelope"] = sel(np.load(p)).reshape(n, T)
    return {k: z(sosfiltfilt(hp, v.astype(np.float64), axis=1)) for k, v in out.items()}


def lagged(x, shift):
    return np.concatenate([np.roll(x, -(shift + l), axis=1) for l in LAGS])


eeg = [load_eeg(e) for e in EEG_EP]
stim = load_stimuli()
Cxx = np.stack([(lambda X: X @ X.T / T)(lagged(x, 0)) for x in eeg])
total = Cxx.sum(0)
eps = np.arange(N_USED)
inv = []
for e in eps:
    A = (total - Cxx[e]) / (N_USED - 1)
    inv.append(np.linalg.inv(A + ALPHA * np.trace(A) / len(A) * np.eye(len(A))))
fx = np.fft.rfft(np.stack(eeg), axis=-1)
shifts = np.arange(-10 * FS, 10 * FS + 1, 5)

for name, y in stim.items():
    # xc[e, ch, k]: mean over t of eeg(t + k) * stim(t), circular
    xc = np.fft.irfft(fx * np.conj(np.fft.rfft(y, axis=-1))[:, None], n=T, axis=-1) / T
    cxy = lambda s: xc[:, :, (s + LAGS) % T].transpose(0, 2, 1).reshape(N_USED, -1)

    def weights(c):
        return [inv[e] @ (c.sum(0) - c[e]) / (N_USED - 1) for e in eps]

    def corr(w, c):
        return np.array([w[e] @ c[e] / np.sqrt(w[e] @ Cxx[e] @ w[e]) for e in eps])

    r = np.stack([corr(weights(cxy(s)), cxy(s)) for s in shifts])
    m = r.mean(1)
    best = int(shifts[m.argmax()])
    far = np.abs(shifts - best) > 2 * FS
    i0 = int(np.flatnonzero(shifts == 0)[0])
    print(f"\n== {name}: best shift {best / FS:+.2f} s, r = {m.max():.4f}; r at shift 0 = {m[i0]:.4f}; "
          f"episodes with r > 0 at best shift: {(r[m.argmax()] > 0).sum()}/{N_USED}")
    print(f"   null from shifts > 2 s away: mean {m[far].mean():.4f}, sd {m[far].std():.4f}, max {m[far].max():.4f}; "
          f"z of best = {(m.max() - m[far].mean()) / m[far].std():.1f}")
    near = np.abs(shifts - best) <= 1.5 * FS
    print("   curve near best:", " ".join(f"{s / FS:+.1f}:{v:.3f}" for s, v in zip(shifts[near], m[near])))
    print("   +4 s:", round(m[shifts == 200][0], 4), " -4 s:", round(m[shifts == -200][0], 4))

    w = weights(cxy(best))
    fine = np.arange(best - 100, best + 101, 2)
    curves = np.stack([corr(w, cxy(s)) for s in fine])
    print("   per-episode r at best shift:", np.round(corr(w, cxy(best)), 3))
    print("   per-episode peak shift (s):", np.round(fine[curves.argmax(0)] / FS, 2))

    pred = np.stack([w[e] @ lagged(eeg[e], best) for e in eps])
    M = z(pred) @ z(y).T / T
    off = M[~np.eye(N_USED, dtype=bool)]
    print(f"   episode pairing: diagonal {np.diag(M).mean():.4f}, off-diagonal {off.mean():.4f} (sd {off.std():.4f}, max {off.max():.4f}); "
          f"right episode ranked first {(M.argmax(1) == eps).sum()}/{N_USED}")
    pc, yc = z(pred.reshape(N_USED, CLIPS_PER_EP, -1)), z(y.reshape(N_USED, CLIPS_PER_EP, -1))
    S = np.einsum("eit,ejt->eij", pc, yc) / pc.shape[-1]
    true = np.einsum("eii->", S) / S.shape[0] / S.shape[1]
    perm = [np.mean([S[e, np.arange(CLIPS_PER_EP), rng.permutation(CLIPS_PER_EP)].mean() for e in eps]) for _ in range(1000)]
    rank = (S > np.einsum("eii->ei", S)[..., None]).mean()
    print(f"   clip pairing: true {true:.4f}, shuffled within episode {np.mean(perm):.4f} (sd {np.std(perm):.4f}, max of 1000 {np.max(perm):.4f}); "
          f"mean percentile rank of the right clip {1 - rank:.3f} (chance 0.5)")
    print("   clip offset:", " ".join(f"{k:+d}:{np.mean([np.diagonal(S[e], k).mean() for e in eps]):.4f}" for k in range(-3, 4)))
    sys.stdout.flush()
