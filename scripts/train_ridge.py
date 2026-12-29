"""Linear baseline: predict the SigLIP frames from the EEG with ridge regression, leave-episodes-out on the training episodes.

Two versions: "frame" uses one decoder for all time points (EEG of [0, 0.7] s after each frame, 2 Hz), "clip" maps the whole
4.5 s window and its band power to the mean embedding. Also the position-only control: no EEG, just the time in the episode.
"""
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

from retrieval_data import FS_NET, N_CLIP, N_FRAME, SPF, TRAIN_EP, TargetSpace, cv_folds, load_eeg, load_frames
from retrieval_metrics import evaluate, rank_matrices, shift_test

ALPHAS = [1e-2, 1e-1, 1, 10, 100]


def unit(x):
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-9)


def frame_features(eeg, tmax=0.7, step=4):
    """episode x frame x (channel * lag); 25 Hz lags."""
    lags = np.arange(0, round(tmax * FS_NET), step)
    x = np.pad(sosfiltfilt(butter(4, 11, fs=FS_NET, output="sos"), eeg, axis=-1), ((0, 0), (0, 0), (0, SPF * 2)), mode="edge")
    t = np.arange(eeg.shape[-1] // SPF) * SPF + SPF // 2
    return x[:, :, t[:, None] + lags].transpose(0, 2, 1, 3).reshape(len(eeg), len(t), -1)


def clip_features(eeg):
    x = np.pad(eeg, ((0, 0), (0, 0), (0, SPF)), mode="edge")
    slow = resample_poly(x, 1, 10, axis=-1)
    t = np.arange(N_CLIP)[:, None] * 40 + np.arange(45)
    wave = slow[:, :, t].transpose(0, 2, 1, 3).reshape(len(eeg), N_CLIP, -1)
    power = []
    for lo, hi in ((1, 4), (4, 8), (8, 13), (13, 30), (30, 40)):
        b = sosfiltfilt(butter(4, [lo, min(hi, 45)], "band", fs=FS_NET, output="sos"), eeg, axis=-1)
        power.append(np.log((b.reshape(len(eeg), 64, N_CLIP, -1) ** 2).mean(-1) + 1e-6).transpose(0, 2, 1))
    power = np.concatenate(power, -1)
    return np.concatenate([wave / np.sqrt(wave.shape[-1]), (power - power.mean(1, keepdims=True)) / np.sqrt(power.shape[-1])], -1)


def position_features(n_ep):
    t = (np.arange(N_CLIP) + 0.5) / N_CLIP
    x = np.exp(-0.5 * ((t[:, None] - np.linspace(0, 1, 25)) / 0.03) ** 2)
    return np.broadcast_to(x, (n_ep, *x.shape)).copy()


def ridge_fit(X, Y, alphas):
    mx, my = X.mean(0), Y.mean(0)
    X, Y = X - mx, Y - my
    if len(X) > X.shape[1]:
        w, v = np.linalg.eigh(X.T @ X)
        b, scale = v.T @ (X.T @ Y), w.mean()
        return [(mx, my, v @ (b / (w[:, None] + a * scale))) for a in alphas]
    w, v = np.linalg.eigh(X @ X.T)
    b, scale = v.T @ Y, w.mean()
    return [(mx, my, X.T @ (v @ (b / (w[:, None] + a * scale)))) for a in alphas]


def scores(pred, target, level):
    """pred, target: clip x frame x dim. "mean" compares clip averages, "seq" the 8 frames in order."""
    if level == "mean":
        return unit(pred.mean(1)) @ unit(target.mean(1)).T
    f = lambda x: unit(unit(x).reshape(len(x), -1))
    return f(pred) @ f(target).T


def fit_predict(kind, Xtr, Ytr, Xva, alphas):
    """Ytr: episode x frame x dim. Returns clip x frame x dim per alpha."""
    if kind != "frame":
        Ytr = Ytr.reshape(len(Ytr), N_CLIP, N_FRAME, -1).mean(2)
    fits = ridge_fit(Xtr.reshape(-1, Xtr.shape[-1]).astype(np.float64), Ytr.reshape(-1, Ytr.shape[-1]).astype(np.float64), alphas)
    out = []
    for mx, my, w in fits:
        p = (Xva.reshape(-1, Xva.shape[-1]) - mx) @ w
        out.append(p.reshape(len(p) // N_FRAME, N_FRAME, -1) if kind == "frame" else np.repeat(p[:, None], N_FRAME, 1))
    return out


if __name__ == "__main__":
    out = Path("runs/ridge_cv")
    out.mkdir(parents=True, exist_ok=True)
    frames, folds, log = load_frames(TRAIN_EP), cv_folds(), []
    at = lambda eps: [TRAIN_EP.index(e) for e in eps]
    for pre in ({"low": 0.5, "high": 40, "whiten": 0.0}, {"low": 0.5, "high": 40, "whiten": 0.1}, {"low": 2, "high": 40, "whiten": 0.1}):
        eeg = load_eeg(TRAIN_EP, **pre)
        feats = {"frame": frame_features(eeg), "clip": clip_features(eeg)}
        if pre["whiten"] == 0:
            feats["position"] = position_features(len(TRAIN_EP))
        for kind, power in itertools.product(feats, (0.0, 0.5)):
            acc = {}
            for tr, va in folds:
                space = TargetSpace(frames[at(tr)], 128, power)
                Y = space(frames)
                target = Y[at(va)].reshape(-1, N_FRAME, 128)
                for a, p in zip(ALPHAS, fit_predict(kind, feats[kind][at(tr)], Y[at(tr)], feats[kind][at(va)], ALPHAS)):
                    for level in ("mean", "seq") if kind == "frame" else ("mean",):
                        s = scores(p, target, level)
                        m = evaluate(s, N_CLIP)
                        m["shift"] = shift_test(rank_matrices(s, N_CLIP)["episode"], N_CLIP, N_CLIP, 2000)["pct"]
                        acc.setdefault((a, level), []).append(m)
            for (a, level), ms in acc.items():
                g = lambda k, q: float(np.mean([m[k][q] for m in ms]))
                row = dict(pre=pre, kind=kind, power=power, alpha=a, level=level, pct_ep=g("episode", "pct"), pct_all=g("all", "pct"),
                           top5_all=g("all", "top5"), top10_all=g("all", "top10"), top10_ep=g("episode", "top10"), med_all=g("all", "medrank"),
                           null=g("shift", "null_mean"), folds=[round(m["episode"]["pct"], 3) for m in ms])
                log.append(row)
                print(f"lp{pre['low']} wh{pre['whiten']} {kind:8s} pow{power} a{a:<6} {level:4s} pct_ep {row['pct_ep']:.4f} (null {row['null']:.4f}) pct_all {row['pct_all']:.4f} "
                      f"top5 {row['top5_all']:.4f} top10 {row['top10_all']:.4f} top10_ep {row['top10_ep']:.4f} med {row['med_all']:.0f} folds {row['folds']}", flush=True)
    json.dump(log, open(out / "cv.json", "w"), indent=1)
