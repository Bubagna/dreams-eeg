"""Check the clip order with the fMRI, which shares the EEG's segment index.

A ridge decoder on 200 principal components is fitted on 17 runs and tested on the 18th, for every lag and every video.
Test episodes (rows 18 and 19) are not analysed. Season 11 (videos 20-29) is a control: subject 1 never saw it.
The first 40 s of each run are left out, because every run starts with a transient and a title card.
"""
import io
import tarfile
from concurrent.futures import ProcessPoolExecutor

import av
import numpy as np
from scipy.signal import butter, sosfiltfilt

from common import CLIPS, CLIPS_PER_EP, N_CLIPS, N_TRAIN_EP, RAW, SCRATCH, SEG_PER_EP

n, N, CUT, NPC, ALPHA = N_TRAIN_EP * SEG_PER_EP, SEG_PER_EP, 50, 200, 0.1
bp = butter(2, [0.01, 0.2], "band", fs=1.25, output="sos")
z = lambda x: (x - x.mean(0)) / (x.std(0) + 1e-6)
eps = np.arange(N_TRAIN_EP)


def gray(i):
    with av.open(str(CLIPS / f"{i:06d}.mp4")) as c:
        return np.stack([f.reformat(width=96, height=64, format="gray").to_ndarray() for f in c.decode(video=0)][:32])


def load_fmri():
    cache = SCRATCH / "fmri_train.npy"
    if not cache.exists():
        Y = np.zeros((n, 18946), np.float32)
        with tarfile.open(RAW / "sub-0001/fMRI_preprocessed_data.tar", "r|", bufsize=1 << 24) as tar:
            for m in tar:
                if m.isfile() and int(m.name.split("/")[-1][:-4]) < n:
                    Y[int(m.name.split("/")[-1][:-4])] = np.load(io.BytesIO(tar.extractfile(m).read()), allow_pickle=False).ravel()
        np.save(cache, Y)
    return np.load(cache).reshape(N_TRAIN_EP, N, -1)


if __name__ == "__main__":
    X = np.stack([z(sosfiltfilt(bp, y, axis=0)[CUT:]).astype(np.float32) for y in load_fmri()])
    flat = X.reshape(-1, X.shape[-1])[::3]
    evals, V = np.linalg.eigh(flat @ flat.T)
    V = (flat.T @ V[:, -NPC:]) / np.sqrt(evals[-NPC:])
    P = X @ V
    print("variance kept", (P ** 2).sum() / (X ** 2).sum())

    with ProcessPoolExecutor(8) as pool:
        s11 = np.stack(list(pool.map(gray, range(N_CLIPS, 8100), chunksize=20)))
    g = np.concatenate([np.load(SCRATCH / "gray_frames.npy")[: N_TRAIN_EP * CLIPS_PER_EP, :32], s11]).astype(np.float32)
    videos = list(range(18)) + list(range(20, 30))
    g = g.reshape(len(videos), CLIPS_PER_EP * 32, -1)
    t = (np.arange(N) + 0.5) * 0.8
    smooth = lambda v, k: np.convolve(v, np.ones(k) / k, "same")
    feats = {"luminance": (g.mean(-1), 8), "frame change": (np.log1p(np.abs(np.diff(g, axis=1, prepend=g[:, :1])).mean(-1)), 8), "contrast": (g.std(-1), 8)}
    env = np.load(SCRATCH / "audio_env_50hz.npy")
    env = env[np.r_[: N_TRAIN_EP * CLIPS_PER_EP, N_CLIPS:len(env)]] if len(env) == 8100 else env[: N_TRAIN_EP * CLIPS_PER_EP]
    feats["audio envelope"] = (env.reshape(-1, CLIPS_PER_EP * 200), 50)
    for name, (s, fs) in feats.items():
        s = np.stack([np.interp(t, np.arange(s.shape[1]) / fs, smooth(v, int(0.8 * fs))) for v in s])
        s = sosfiltfilt(bp, s, axis=1)
        L = np.arange(-15, 16)
        pad = 15
        # stimulus at t - lag for volumes t inside the analysed window
        idx = np.arange(CUT + pad, N - pad)
        A, B = P[:, pad: N - CUT - pad], lambda k: np.stack([z(v[idx - k]) for v in s])
        C = np.einsum("eti,etj->eij", A, A)
        W = lambda y: [np.linalg.solve((K := C.sum(0) - C[e]) + ALPHA * np.trace(K) / NPC * np.eye(NPC),
                                       sum(A[f].T @ y[f] for f in eps if f != e)) for e in eps]
        r = np.stack([[np.corrcoef(A[e] @ w, B(int(k))[e])[0, 1] for e, w in enumerate(W(B(int(k))))] for k in L])
        m = r.mean(1)
        b = int(L[m.argmax()])
        y = B(b)
        M = np.array([[np.corrcoef(A[e] @ w, v)[0, 1] for v in y] for e, w in enumerate(W(y))])
        own = M[eps, eps]
        off = np.array([M[e, v] for e in eps for v in range(M.shape[1]) if v != e])
        print(f"== {name}: best lag {b * 0.8:+.1f} s, held-out r {m.max():.3f}, |lag|>6 s: {np.abs(m[np.abs(L - b) > 7]).max():.3f} max; "
              f"own video {own.mean():.3f}, other videos {off.mean():.3f} (sd {off.std():.3f}); right video first of {M.shape[1]}: {(M.argmax(1) == eps).sum()}/18")
        print("   curve", " ".join(f"{k * 0.8:+.1f}:{v:.3f}" for k, v in zip(L, m)))
        print("   per run", np.round(own, 2))

        # decoder fitted on the season 7 runs only, then matched against every video and lag
        fit = range(10)
        w = np.linalg.solve((K := C[:10].sum(0)) + ALPHA * np.trace(K) / NPC * np.eye(NPC), sum(A[f].T @ y[f] for f in fit))
        for e in range(10, N_TRAIN_EP):
            q = np.stack([[np.corrcoef(A[e] @ w, v)[0, 1] for v in B(int(k))] for k in range(b - 8, b + 9)])
            top = np.argsort(q.max(0))[::-1][:2]
            print(f"   run {e}: " + ", ".join(f"video {videos[v]} r {q[:, v].max():.2f} at {(q[:, v].argmax() - 8) * 0.8:+.1f} s" for v in top) + f"; assumed video r {q[8, e]:.2f}")
