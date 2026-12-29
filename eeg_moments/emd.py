"""Data, linear model and statistics for the retrieval test on EEG Moments.

Video v (1..1102) is row v-1 everywhere; rows below 1000 are training videos. All statistics used to scale the EEG come from the
training trials of the same session, so the test trials never enter a fit.
"""
from pathlib import Path

import numpy as np

ROOT = Path.home() / "dreams/scratch/eeg_moments"
RUNS = Path.home() / "dreams/runs/eeg_moments"
N_TRAIN, N_TEST = 1000, 102
T0 = 10  # sample of the stimulus onset at 100 Hz
OCCIPITAL = ("O", "PO", "OI", "POO")
FRONTAL = ("Fp", "AFp", "AF", "AFF", "F")


def load(sub):
    import pandas as pd

    d = ROOT / f"sub-{sub:02}"
    t = pd.read_csv(d / "trials.csv")
    t["row"] = t.video - 1
    return np.load(d / "eeg.npy", mmap_mode="r"), t


def channel_group(names, prefixes, n=None):
    """Channels whose letters before the number are exactly one of the prefixes."""
    pick = [i for i, c in enumerate(names) if c.rstrip("0123456789zh") in prefixes]
    return pick if n is None else pick[:n]


def whitener(x, amount):
    """x: trial x channel x time, already centred. Shrunk channel covariance of the trial residuals."""
    c = np.einsum("ict,idt->cd", x, x) / (x.shape[0] * x.shape[2])
    c = (1 - amount) * c + amount * np.trace(c) / len(c) * np.eye(len(c))
    w, v = np.linalg.eigh(c)
    return (v * w ** -0.5) @ v.T


def zscored(eeg, t, whiten, channels=None, clip=5.0):
    """Per session: minus the mean and divided by the SD over training trials at every channel and time, optional whitening."""
    out = np.empty((len(t), len(channels) if channels is not None else eeg.shape[1], eeg.shape[2]), np.float32)
    for s in range(1, 9):
        i = np.flatnonzero(t.session == s)
        x = np.nan_to_num(eeg[i[0]:i[-1] + 1].astype(np.float64))
        if channels is not None:
            x = x[:, channels]
        tr = (t.row.to_numpy()[i] < N_TRAIN)
        x = np.clip((x - x[tr].mean(0)) / (x[tr].std(0) + 1e-12), -clip, clip)
        if whiten > 0:
            x = np.einsum("cd,idt->ict", whitener(x[tr], whiten), x)
            x = np.clip((x - x[tr].mean(0)) / x[tr].std(0), -clip, clip)
        out[i] = x
    return out


def binned(x, start, stop, step, t0=T0):
    """Mean over consecutive bins of `step` samples in [start, stop) samples after onset, flattened."""
    a, n = t0 + start, (stop - start) // step
    y = x[..., a:a + n * step]
    return y.reshape(*y.shape[:-1], n, step).mean(-1).reshape(len(x), -1)


def average(x, row, n_rows, pick=None):
    """Mean over the trials of each video; pick: optional subset of trials. Returns rows x features and the number of trials."""
    idx = np.arange(len(row)) if pick is None else pick
    out, n = np.zeros((n_rows, x.shape[1]), np.float64), np.bincount(row[idx], minlength=n_rows)
    order = idx[np.argsort(row[idx], kind="stable")]
    edges = np.concatenate([[0], np.cumsum(n)])
    for r in np.flatnonzero(n):
        out[r] = x[order[edges[r]:edges[r + 1]]].mean(0)
    return out, n


def pick_reps(row, rows, k, rng):
    """k random trials of each requested video, or all of them if fewer were kept."""
    return np.concatenate([rng.permutation(np.flatnonzero(row == r))[:k] for r in rows])


class Space:
    """Centre and PCA of the target vectors, fitted on training videos; power is the strength of the whitening."""

    def __init__(self, Y, dim, power):
        self.mean = Y.mean(0)
        u, s, vt = np.linalg.svd(Y - self.mean, full_matrices=False)
        k = min(dim, int((s > s[0] * 1e-6).sum()))
        self.proj = vt[:k].T * (s[:k] / np.sqrt(len(Y))) ** -power

    def __call__(self, Y):
        return (Y - self.mean) @ self.proj


class Ridge:
    """Dual ridge; the kernel is decomposed once and any alpha (relative to the mean eigenvalue) and target can follow."""

    def __init__(self, X):
        self.mean = X.mean(0)
        self.X = X - self.mean
        w, self.v = np.linalg.eigh(self.X @ self.X.T)
        self.w, self.scale = np.maximum(w, 0), w.mean()

    def basis(self, Xnew):
        return ((Xnew - self.mean) @ self.X.T) @ self.v

    def coef(self, Y, alpha):
        self.my = Y.mean(0)
        return (self.v.T @ (Y - self.my)) / (self.w[:, None] + alpha * self.scale)


def unit(x):
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-12)


def ranks(score):
    """rank[i, j] of candidate j for EEG i, ties count half (same definition as in the CineBrain tests)."""
    s = np.sort(score, 1)
    lo = np.stack([np.searchsorted(a, b, "left") for a, b in zip(s, score)])
    hi = np.stack([np.searchsorted(a, b, "right") for a, b in zip(s, score)])
    return score.shape[1] - (lo + hi) / 2 + 0.5


def pct(r, n):
    return 1 - (r - 1) / (n - 1)


def folds(seed=0, k=5):
    """Fold of every training video, balanced over the four quarters that were shown in different sessions."""
    rng, f = np.random.default_rng(seed), np.empty(N_TRAIN, int)
    for q in range(4):
        f[q * 250:(q + 1) * 250] = rng.permutation(np.arange(250) % k)
    return f


def label_test(R, n_perm=10000, seed=0):
    """R[i, j]: rank of video j for the EEG of video i (may be a mean over draws). One-sided permutation of the video labels."""
    n, rng = R.shape[1], np.random.default_rng(seed)
    P = pct(R, n)
    i = np.arange(len(P))
    obs, null = np.diag(P).mean(), np.array([P[i, rng.permutation(n)].mean() for _ in range(n_perm)])
    return dict(pct=float(obs), null_mean=float(null.mean()), null_sd=float(null.std()), p=float((1 + (null >= obs - 1e-12).sum()) / (1 + n_perm)))


def boot(v, n_boot=10000, seed=0, f=np.mean):
    """95 % interval, videos resampled, candidates fixed."""
    rng = np.random.default_rng(seed)
    b = f(np.asarray(v)[rng.integers(0, len(v), (n_boot, len(v)))], axis=1)
    return [float(q) for q in np.percentile(b, [2.5, 97.5])]


def report(score, seed=0):
    """All measures of one score matrix, EEG of video i x candidate j."""
    R = ranks(score)
    d, n = np.diag(R), len(R)
    out = label_test(R, seed=seed)
    rng = np.random.default_rng(seed)
    i, perms = np.arange(n), [rng.permutation(n) for _ in range(10000)]
    for k in (1, 5):
        h, null = float((d <= k).mean()), np.array([(R[i, p] <= k).mean() for p in perms])
        out[f"top{k}"], out[f"p_top{k}"], out[f"ci_top{k}"] = h, float((1 + (null >= h - 1e-12).sum()) / 10001), boot(d <= k)
    out["median_rank"], out["ci_median_rank"] = float(np.median(d)), boot(d, f=np.median)
    out["ci"], out["n"], out["ranks"] = boot(pct(d, n)), n, d.tolist()
    return out


def paired(a, b, seed=0, n=10000):
    """Mean difference of the percentile ranks on the same videos, interval by bootstrap, two-sided sign-flip p."""
    a, b = (1 - (np.asarray(v) - 1) / (N_TEST - 1) for v in (a, b))
    d, rng = a - b, np.random.default_rng(seed)
    null = np.abs((rng.choice([-1, 1], (n, len(d))) * d).mean(1))
    return dict(diff=float(d.mean()), ci=boot(d), p=float((1 + (null >= abs(d.mean()) - 1e-12).sum()) / (1 + n)))


def show(name, r):
    return (f"{name:34s} rank {r['pct']:.3f} [{r['ci'][0]:.3f}, {r['ci'][1]:.3f}] p {r['p']:.4f} | top1 {r['top1']:.3f} top5 {r['top5']:.3f} "
            f"median {r['median_rank']:.1f} of {r['n']}")
