"""Data, normalisation, splits, ridge and network for the cross-person study. See notes/cross_person_protocol_2026-12-29.md

Everything runs on one device. `P` is the new person, `others` the people used for pre-training. No function reads a video of the held-out fold unless it is asked to predict it.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "eeg_moments"), str(HERE.parent / "eeg_moments/electrodes")]
from emd import N_TRAIN, ROOT, Space, folds  # noqa: E402

RUN = Path.home() / "dreams/runs/cross_person"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
SUBS, SEED, K = (1, 2, 3, 4, 5, 6), 100, 5
SIZES = (0, 104, 313, 626, 1252, 2504, 99999)  # calibration trials; 5.75 s each
MINUTES = {104: 10, 313: 30, 626: 60, 1252: 120, 2504: 240}
FOLD = folds(seed=SEED)
QUARTER = np.arange(N_TRAIN) // 250
NAMES = json.load(open(ROOT / "sub-01/info.json"))["eeg"]["ch_names"] if (ROOT / "sub-01").exists() else []
POST = ("O1 Oz O2 PO7 PO3 POz PO4 PO8 PO9 PO10 P7 P3 P1 P2 P4 P8 O9 O10 OI1h OI2h POO1 POO2 POO9h POO10h PPO1h PPO2h PPO5h PPO6h PPO9h PPO10h P5 P6 Pz P9 P10").split()
EPS = 1e-12
torch.use_deterministic_algorithms(True, warn_only=True)  # otherwise index_add_ sums in a random order and runs differ in the last bits


# ---------- data
class Person:
    """Trials of the 1000 training videos. x: trial x channel x 360 samples (100 Hz, -0.1 to 3.5 s), in microvolt."""

    def __init__(self, sub):
        d = ROOT / f"sub-{sub:02}"
        t = np.array([[int(r[k]) for k in ("session", "run", "trial", "video")] for r in csv.DictReader(open(d / "trials.csv"))])
        i = np.flatnonzero(t[:, 3] <= N_TRAIN)
        assert json.load(open(d / "info.json"))["eeg"]["ch_names"] == NAMES
        m = np.load(d / "eeg.npy", mmap_mode="r")
        assert len(m) == len(t) and m.shape[1:] == (127, 360)
        x = np.empty((len(i), 127, 360), np.float32)
        for a in range(0, len(i), 500):  # only rows of training videos are read
            x[a:a + 500] = np.nan_to_num(m[i[a:a + 500]])
        self.sub, self.x = sub, torch.from_numpy(x).to(DEV) * 1e6
        self.t, self.key = t[i], [tuple(r) for r in t[i][:, :3]]
        self.ses, self.video = torch.as_tensor(t[i, 0] - 1, device=DEV), torch.as_tensor(t[i, 3] - 1, device=DEV)

    def on(self, videos):
        """Mask of the trials that show one of these videos."""
        m = torch.zeros(N_TRAIN, dtype=torch.bool, device=DEV)
        m[torch.as_tensor(videos, device=DEV)] = True
        return m[self.video]


def bins50(x, a, b):
    """Mean in bins of 50 ms, [a, b) seconds after the onset."""
    i, n = round((a + 0.1) * 100), round((b - a) / 0.05)
    return x[..., i:i + 5 * n].reshape(*x.shape[:-1], n, 5).mean(-1)


def targets(shuffle=None):
    """SigLIP 2 vectors of the 1000 training videos. shuffle: seed of a permutation inside fold and quarter."""
    Y = np.load(ROOT / "targets/semantic.npy")[:N_TRAIN].astype(np.float64)
    return Y if shuffle is None else Y[permutation(shuffle)]


def permutation(seed):
    rng, p = np.random.default_rng(seed), np.arange(N_TRAIN)
    for f in range(K):
        for q in range(4):
            i = np.flatnonzero((FOLD == f) & (QUARTER == q))
            p[i] = rng.permutation(i)
    return p


def space(Y, tr, dim, power):
    return torch.as_tensor(Space(Y[tr], dim, power)(Y), dtype=torch.float32, device=DEV)


def order_of_trials(person, videos, draw, sessions=None):
    """Variety first: one random trial of every video in random order, then a second one, ... Returns trial numbers; prefixes are the nested calibration sets."""
    rng = np.random.default_rng([draw, person.sub, int(np.sum(videos)) % 100003])
    v, s = person.t[:, 3] - 1, person.t[:, 0]
    keep = np.flatnonzero(np.isin(v, videos) & (np.isin(s, sessions) if sessions is not None else True))
    keep = rng.permutation(keep)
    seen, turn = {}, np.empty(len(keep), int)
    for j, i in enumerate(keep):
        turn[j] = seen.get(v[i], 0)
        seen[v[i]] = turn[j] + 1
    return keep[np.argsort(turn, kind="stable")]


# ---------- normalisation
def moments(x, ses, cal, prior=50.0):
    """Mean and variance per session (8) of the calibration trials, pulled towards those of all calibration trials with the weight of `prior` trials."""
    z = x[cal].double()
    s = ses[cal]
    m0, v0 = z.mean(0), z.var(0, unbiased=False)
    M, V = [], []
    for k in range(8):
        i = s == k
        n = int(i.sum())
        if n == 0:
            M.append(m0), V.append(v0)
            continue
        m = (z[i].sum(0) + prior * m0) / (n + prior)
        M.append(m), V.append((((z[i] - m) ** 2).sum(0) + prior * v0) / (n + prior))
    return torch.stack(M), torch.stack(V), m0, v0


def covariances(z, ses, cal, prior=50.0):
    """Channel covariance per session, same rule, plus the pooled one."""
    s = ses[cal]
    C = torch.zeros(8, z.shape[1], z.shape[1], device=z.device, dtype=torch.float64)
    n = torch.zeros(8, device=z.device, dtype=torch.float64)
    for k in range(8):
        i = cal[s == k]
        if len(i):
            q = z[i].transpose(0, 1).reshape(z.shape[1], -1).double()
            C[k], n[k] = q @ q.T / z.shape[2], len(i)
    C0 = C.sum(0) / n.sum()
    return (C + prior * C0) / (n + prior)[:, None, None], C0


def inverse_root(C, amount=0.1):
    C = (1 - amount) * C + amount * C.diagonal(dim1=-2, dim2=-1).mean(-1)[..., None, None] * torch.eye(C.shape[-1], device=C.device, dtype=C.dtype)
    w, v = torch.linalg.eigh(C)
    return (v * w[..., None, :] ** -0.5) @ v.transpose(-1, -2)


def standardise(x, ses, M, V, clip=5.0):
    return ((x - M[ses].float()) / (V[ses].float().sqrt() + EPS)).clamp(-clip, clip)


class Stats:
    """Everything the normalisation of one person needs. cal: numbers of the trials that may be used. Apply with `use` to any trials of that person."""

    def __init__(self, x, ses, cal):
        cal = torch.as_tensor(cal, device=x.device)
        self.a = moments(x, ses, cal)
        z = standardise(x[cal], ses[cal], self.a[0], self.a[1])
        j = torch.arange(len(cal), device=x.device)
        C, self.C0 = covariances(z, ses[cal], j)
        self.W = inverse_root(C)
        z = self.white(z, ses[cal])
        self.b = moments(z, ses[cal], j)
        W0 = inverse_root(self.C0)
        self.erp = W0 @ (self.a[2] / (self.a[3].sqrt() + EPS))  # mean response over all videos, whitened

    def white(self, z, ses):
        out = torch.empty_like(z)
        W = self.W.float()
        for k in range(8):
            i = ses == k
            if i.any():
                out[i] = torch.einsum("cd,idt->ict", W[k], z[i])
        return out

    def use(self, x, ses):
        return standardise(self.white(standardise(x, ses, *self.a[:2]), ses), ses, *self.b[:2])


class GroupStats(Stats):
    """Average statistics of the others, for a person of whom nothing is known."""

    def __init__(self, S):
        same = lambda v: v[None].expand(8, *v.shape)
        mean = lambda f: torch.stack([f(s) for s in S]).mean(0)
        self.a = same(mean(lambda s: s.a[2])), same(mean(lambda s: s.a[3]))
        self.C0 = mean(lambda s: s.C0)
        self.W = same(inverse_root(self.C0))
        self.b = same(mean(lambda s: s.b[2])), same(mean(lambda s: s.b[3]))
        self.erp = None


def video_means(z, video, n=N_TRAIN):
    """video x features and number of trials."""
    c = torch.bincount(video, minlength=n)
    out = torch.zeros(n, *z.shape[1:], device=z.device)
    out.index_add_(0, video, z)
    return out / c.clamp(min=1).reshape(-1, *[1] * (z.dim() - 1)), c


def procrustes(S, kappa=0.01):
    """Rotation R that maximises tr(R' S) with S = reference x source' (both with unit norm), pulled towards the identity."""
    u, _, vt = torch.linalg.svd(S + kappa * torch.eye(len(S), device=S.device, dtype=S.dtype))
    return u @ vt


def rotate_to(ref, src):
    return procrustes((ref @ src.T) / (ref.norm() * src.norm()))


# ---------- scoring
def pct(score, right):
    """Percentile rank of candidate right[i] in row i, ties half. score may have leading batch dimensions."""
    d = torch.gather(score, -1, right.expand(score.shape[:-1])[..., None])
    n = score.shape[-1]
    return ((score < d).sum(-1) + 0.5 * ((score == d).sum(-1) - 1)) / (n - 1)


def unit(x):
    return x / (x.norm(dim=-1, keepdim=True) + EPS)


def score(pred, cand, right):
    """pred: ... x trial x dim, cand: candidate x dim."""
    return pct(unit(pred) @ unit(cand).T, right)


# ---------- ridge in primal form: sums of squares per person can be added with any weight
ALPHAS = np.logspace(-1, 3, 9)


class Gram:
    """X'X, X'Y and the number of rows of one person, X and Y centred on their own means."""

    def __init__(self, X, Y):
        self.mx, self.n = X.mean(0), len(X)
        X = X - self.mx
        self.A, self.B = X.T @ X, X.T @ (Y - Y.mean(0))


def ridge(parts, weights, alphas):
    """Weights (alpha x feature x dim). alpha is relative to the mean eigenvalue of the kernel, as in emd.Ridge."""
    A, B = sum(w * g.A for g, w in zip(parts, weights)), sum(w * g.B for g, w in zip(parts, weights))
    scale = A.diagonal().sum() / sum(w * g.n for g, w in zip(parts, weights))
    A, B, scale = A / scale, B / scale, 1.0
    I = torch.eye(len(A), device=A.device, dtype=A.dtype)
    L = torch.linalg.cholesky(torch.stack([A + float(a) * I for a in alphas]))
    return torch.cholesky_solve(B[None].expand(len(alphas), *B.shape), L)


def emphasis(names, n_bins, kind):
    """Square root of the weight of every feature (channel x bin, channels first)."""
    r = torch.tensor([c in POST for c in names], dtype=torch.float32, device=DEV)
    w = r / r.sum() + 0.1 / len(names) if kind else torch.ones(len(names), device=DEV) / len(names)
    return w.sqrt().repeat_interleave(n_bins)
