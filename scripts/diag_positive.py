"""What can be decoded at all from this EEG, with the same preprocessing, folds and retrieval metric (training episodes only).

1. Linear decoders of simple stimulus time courses: audio envelope, luminance, frame change, change of the SigLIP frame.
2. The same encoder and loss as for SigLIP, but trained to match the audio envelope: shows that the pipeline can learn.
3. Which SigLIP components follow the EEG: held-out correlation per component against circular shifts.
"""
import numpy as np
import torch
from scipy.signal import butter, sosfiltfilt

from common import CLIPS_PER_EP, SCRATCH
from retrieval_data import FS_NET, N_CLIP, N_FRAME, TRAIN_EP, cv_folds, load_eeg, load_frames
from retrieval_metrics import evaluate, rank_matrices, shift_test
from train_encoder import DEFAULT, DEV, Targets, judge, predict, train
from train_ridge import frame_features, ridge_fit, scores

FS50, T = 50, N_CLIP * 200
z = lambda x, a=-1: (x - x.mean(a, keepdims=True)) / (x.std(a, keepdims=True) + 1e-9)
at = lambda eps: [TRAIN_EP.index(e) for e in eps]
frames, eeg = load_frames(TRAIN_EP), load_eeg(TRAIN_EP, low=0.5, high=40, whiten=0.1)

g = np.load(SCRATCH / "gray_frames.npy", mmap_mode="r").reshape(30, CLIPS_PER_EP, 33, -1)
gray = np.stack([g[e - 1, :N_CLIP, :32].reshape(N_CLIP * 32, -1).astype(np.float32) for e in TRAIN_EP])
t50 = (np.arange(T) + 0.5) / FS50
up = lambda v, fs: np.stack([np.interp(t50, (np.arange(len(x)) + 0.5) / fs, x) for x in v])
stim = {
    "audio envelope": np.load(SCRATCH / "audio_env_50hz.npy").reshape(30, -1)[[e - 1 for e in TRAIN_EP], :T].astype(np.float64),
    "luminance": up(gray.mean(-1), 8),
    "frame change": up(np.log1p(np.abs(np.diff(gray, axis=1, prepend=gray[:, :1])).mean(-1)), 8),
    "SigLIP change": up(1 - (frames * np.roll(frames, 1, 1)).sum(-1), 2),
}
bp = butter(2, [0.5, 8], "band", fs=FS50, output="sos")
stim = {k: z(sosfiltfilt(bp, v, axis=-1)) for k, v in stim.items()}

lags = np.arange(0, 26)
low = z(sosfiltfilt(butter(2, 8, fs=FS_NET, output="sos"), eeg, axis=-1)[..., ::2])
X = np.stack([np.concatenate([np.roll(x, -k, 1) for k in lags]).T for x in low]).astype(np.float32)
C = np.stack([x.T.astype(np.float64) @ x for x in X]) / T
print("== linear decoders, EEG 0-0.5 s after the stimulus, clips of the same episode as candidates")
for name, y in stim.items():
    b, ms, r = np.stack([x.T @ v for x, v in zip(X, y)]) / T, [], []
    for tr, va in cv_folds():
        A = C[at(tr)].mean(0)
        w = np.linalg.solve(A + 0.1 * np.trace(A) / len(A) * np.eye(len(A)), b[at(tr)].mean(0))
        p = X[at(va)] @ w
        r += [np.corrcoef(a, c)[0, 1] for a, c in zip(p, y[at(va)])]
        f = lambda v: z(v.reshape(2 * N_CLIP, -1))
        S = f(p) @ f(y[at(va)]).T
        ms.append({**evaluate(S, N_CLIP), "t": shift_test(rank_matrices(S, N_CLIP)["episode"], N_CLIP, N_CLIP, 2000)["pct"]})
    m = lambda a, k: np.mean([x[a][k] for x in ms])
    print(f"{name:15s} r {np.mean(r):.4f} ({(np.array(r) > 0).sum()}/8 > 0) pct_ep {m('episode', 'pct'):.4f} pct_all {m('all', 'pct'):.4f} top1 {m('all', 'top1'):.4f} top5 {m('all', 'top5'):.4f} "
          f"top10 {m('all', 'top10'):.4f} | fold z {[round((x['t']['obs'] - x['t']['null_mean']) / x['t']['null_sd'], 1) for x in ms]}", flush=True)

print("== encoder trained on the audio envelope (25 samples per 0.5 s step)")
Y = torch.tensor(stim["audio envelope"].reshape(8, N_CLIP * N_FRAME, 25).astype(np.float32), device=DEV)
E = torch.tensor(eeg, device=DEV)
c = {**DEFAULT, "dim": 25, "loss_on": "seq", "mask_cos": 1.1}


def flat_judge(p, y):
    f = lambda v: z(v.reshape(len(v), -1))
    S = f(p) @ f(y).T
    return evaluate(S, N_CLIP)


curves = []
for tr, va in cv_folds():
    target = Y[at(va)].cpu().numpy().reshape(-1, N_FRAME, 25)
    curves.append(train(E[at(tr)], Y[at(tr)], c, 0, lambda m: flat_judge(predict(m, E[at(va)], c), target))[1])
for i in range(len(curves[0])):
    m = lambda a, k: np.mean([x[i][2][a][k] for x in curves])
    print(f"step {curves[0][i][0]} loss {np.mean([x[i][1] for x in curves]):.3f} pct_ep {m('episode', 'pct'):.4f} pct_all {m('all', 'pct'):.4f} top1 {m('all', 'top1'):.4f} top5 {m('all', 'top5'):.4f} top10 {m('all', 'top10'):.4f}", flush=True)

print("== held-out correlation per SigLIP component (position removed), pooled over the 8 episodes, z against circular shifts")
F = frame_features(eeg)
for label, local in (("full", 0.0), ("minus running mean of 60 s", 60.0)):
    zs = []
    for a in (1.0, 100.0):
        R = 0
        for tr, va in cv_folds():
            tg = Targets(frames, {**DEFAULT, "dim": 64, "local_s": local})  # one common space, so that components can be pooled
            Yc = tg(frames).astype(np.float64)
            mx, my, w = ridge_fit(F[at(tr)].reshape(-1, F.shape[-1]).astype(np.float64), Yc[at(tr)].reshape(-1, 64), [a])[0]
            for e in at(va):
                P, Q = z((F[e] - mx) @ w, 0), z(Yc[e], 0)
                R = R + np.fft.irfft(np.conj(np.fft.rfft(P, axis=0)) * np.fft.rfft(Q, axis=0), n=len(P), axis=0) / len(P) / 8
        far = R[40:-40]
        zc = (R[0] - far.mean(0)) / far.std(0)
        tot = (R[0].mean() - far.mean(1).mean()) / far.mean(1).std()
        print(f"{label}, alpha {a}: mean r {R[0].mean():.4f}, z of the mean {tot:.2f}, components with z > 3: {[(int(i), round(float(zc[i]), 1), round(float(R[0][i]), 3)) for i in np.flatnonzero(zc > 3)]}, z sd {zc.std():.2f}", flush=True)
