"""Cross-validation on the 1000 training videos: self-contained time windows, removal of motion and of eye signals. Uses the linear model of emd.py.

Row v-1 is video v. No statistic (mean, SD, whitening, regressions, principal components) ever uses a held-out video; `tr` always means training rows.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.signal import firwin

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from categories import categories  # noqa: E402
from emd import N_TRAIN, ROOT, Ridge, average, folds, load, unit, whitener  # noqa: E402

ALPHAS = [0.01, 0.1, 1, 10, 100, 1000]
DIM, K = 128, 5
QUARTER = np.arange(N_TRAIN) // 250


def bins(x, a, b, fs=100, t0=0.1):
    """Mean over bins of 50 ms in [a, b) seconds. x: trial x channel x time starting at -0.1 s."""
    s = round(0.05 * fs)
    i, n = round((a + t0) * fs), round((b - a) / 0.05)
    return x[..., i:i + n * s].reshape(*x.shape[:-1], n, s)


def detrend(x, order=2):
    """Remove a polynomial from every trial and channel, using only the bins given."""
    q = np.linalg.qr(np.vander(np.linspace(-1, 1, x.shape[-1]), order + 1))[0].astype(x.dtype)
    return x - (x @ q) @ q.T


class Subject:
    def __init__(self, sub):
        self.sub = sub
        self.eeg, self.t = load(sub)
        self.row, self.ses = self.t.row.to_numpy(), self.t.session.to_numpy()
        d = ROOT / f"sub-{sub:02}"
        y = pd.read_csv(d / "eye_trials.csv").reset_index(names="pos")
        m = self.t.merge(y, on=["session", "run", "trial"], how="left", suffixes=("", "_eye"))
        assert len(m) == len(self.t) and (m.video_eye.isna() | (m.video_eye == m.video)).all()
        self.has_eye = m.pos.notna().to_numpy()
        eye = np.load(d / "eye.npy").astype(np.float64)
        self.eye = np.full((len(m), *eye.shape[1:]), np.nan)
        self.eye[self.has_eye] = eye[m.pos[self.has_eye].astype(int)]

    def trials(self, a, b):
        return np.nan_to_num(bins(self.eeg, a, b).mean(-1).astype(np.float32))

    def eye_trials(self, a, b, tr):
        """x, y, pupil, missing samples, gaze speed in bins of 50 ms from 200 ms before the window. Scaled with the training trials; trials without data are zero."""
        a = max(a - 0.2, -0.1)
        x, ok = self.eye.copy(), np.isin(self.row, tr) & self.has_eye
        for s in range(1, 9):
            i, j = self.ses == s, ok & (self.ses == s)
            med = np.nanmedian(x[j], (0, 2), keepdims=True)
            sd = 1.4826 * np.nanmedian(np.abs(x[j] - med), (0, 2), keepdims=True)
            z = np.clip((x[i] - med) / sd, -10, 10)
            x[i] = z - np.nanmean(z[ok[i]], 0)
        speed = np.sqrt((np.diff(x[:, :2], axis=-1, prepend=x[:, :2, :1]) ** 2).sum(1, keepdims=True))
        x = np.concatenate([x, np.isnan(x[:, :1]).astype(float), np.minimum(speed, 5)], 1)
        x = np.repeat(x, 2, axis=-1)  # 50 Hz to 100 Hz, so that the bins are those of the EEG
        y = bins(x, a, b)
        n = np.isfinite(y).sum(-1)
        y = (np.nansum(y, -1) / np.maximum(n, 1)).reshape(len(y), -1)
        y = (y - y[ok].mean(0)) / (y[ok].std(0) + 1e-9)
        y[~self.has_eye] = 0
        return y

    def features(self, a, b, tr, poly=False, eyes=False, extra=None, pre=None):
        """Video x feature (1102 rows). extra: trial x channel x time signal at 100 Hz added to the EEG (simulations). pre: function applied to
        the bins of the window. eyes="squares": squares and products of the eye signals are removed too."""
        x = self.trials(a, b)
        if extra is not None:
            x = x + bins(extra, a, b).mean(-1)
        if poly:
            x = detrend(x)
        if pre is not None:
            x = pre(x)
        ok, out = np.isin(self.row, tr), np.empty_like(x)
        for s in range(1, 9):
            i = np.flatnonzero(self.ses == s)
            z, j = x[i].astype(np.float64), ok[i]
            if not j.any():  # only in the identity test, where one of the two sessions is hidden
                out[i] = 0
                continue
            z = np.clip((z - z[j].mean(0)) / (z[j].std(0) + 1e-12), -5, 5)
            z = np.einsum("cd,idt->ict", whitener(z[j], 0.1), z)
            out[i] = np.clip((z - z[j].mean(0)) / z[j].std(0), -5, 5)
        x, row = out.reshape(len(out), -1), self.row
        if eyes:
            E = self.eye_trials(a, b, tr)
            f = ok & self.has_eye
            if eyes == "squares":
                n = E.shape[1] // 5
                g = E.reshape(len(E), 5, n)
                q = np.concatenate([g[:, :3] ** 2, g[:, :1] * g[:, 1:2], g[:, :1] * g[:, 2:3], g[:, 1:2] * g[:, 2:3]], 1).reshape(len(E), -1)
                q = np.clip((q - q[f].mean(0)) / (q[f].std(0) + 1e-9), -5, 5)
                q[~self.has_eye] = 0
                E = np.c_[E, q]
            C = E[f].T @ E[f]
            C[np.diag_indices(len(C))] += 0.01 * f.sum()
            x = x - (E @ np.linalg.solve(C, E[f].T @ x[f])).astype(np.float32)
            x, row, E = x[self.has_eye], row[self.has_eye], E[self.has_eye]
        X, n = average(x, row, 1102)
        assert (n[tr] > 0).all()
        if eyes:
            V = average(E, row, 1102)[0]
            mu = V[tr].mean(0)
            G = (V - mu) @ np.linalg.svd(V[tr] - mu, full_matrices=False)[2][:50].T
            G = np.c_[np.ones(1102), G]
            X = X - G @ np.linalg.lstsq(G[tr], X[tr], rcond=None)[0]
        return X

    def eye_features(self, a, b, tr):
        return average(self.eye_trials(a, b, tr)[self.has_eye], self.row[self.has_eye], 1102)[0]


class Model:
    """Ridge on one feature matrix: outer fit on `tr`, inner fits that leave out one of the groups of `inner` (labels of the rows of tr)."""

    def __init__(self, X, tr, va, inner):
        self.tr, self.va, self.inner = tr, va, inner
        self.outer = Ridge(X[tr])
        self.B = self.outer.basis(X[va])
        self.parts = []
        for g in np.unique(inner):
            i, j = np.flatnonzero(inner != g), np.flatnonzero(inner == g)
            m = Ridge(X[tr[i]])
            self.parts.append((i, j, m, m.basis(X[tr[j]])))

    def choose(self, A, crit):
        """crit(prediction, positions inside tr) -> value to maximise."""
        v = np.zeros(len(ALPHAS))
        for i, j, m, B in self.parts:
            my, S = A[i].mean(0), m.v.T @ (A[i] - A[i].mean(0))
            for k, al in enumerate(ALPHAS):
                v[k] += crit((B / (m.w + al * m.scale)) @ S + my, j) / len(self.parts)
        return ALPHAS[int(v.argmax())]

    def predict(self, A, alpha):
        W = self.outer.coef(A, alpha)
        return self.B @ W + self.outer.my

    def crossfit(self, A, alpha):
        """Prediction of every training row by the inner model that did not see it."""
        P = np.empty_like(A)
        for i, j, m, B in self.parts:
            W = m.coef(A[i], alpha)
            P[j] = B @ W + m.my
        return P

    def retrieval(self, A, C):
        """A: targets of tr, C: targets of va. Returns the score matrix EEG of va x candidate va, and alpha."""
        al = self.choose(A, lambda p, j: diag_pct(unit(p) @ unit(A[j]).T).mean())
        return unit(self.predict(A, al)) @ unit(C).T, al

    def labels(self, L, Lva):
        al = self.choose(L, lambda p, j: np.nanmean(auc(p, L[j] > 0.5)))
        return self.predict(L, al), al


def diag_pct(S):
    """Percentile rank of the right candidate (the diagonal), ties count half, 1 = first."""
    d = np.diag(S)[:, None]
    return ((S < d).sum(1) + 0.5 * ((S == d).sum(1) - 1)) / (S.shape[1] - 1)


def auc(p, y):
    """Area under the ROC curve of every column, NaN if one class is empty."""
    r = p.argsort(0).argsort(0) + 1.0  # predictions are continuous, no ties
    n1, n0 = y.sum(0), (~y).sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return ((r * y).sum(0) - n1 * (n1 + 1) / 2) / (n1 * n0)


def pca(Y, tr, dim=DIM):
    """Centred projection on the first components of the training rows; the same subspace as emd.Space with power 0."""
    Z = Y - Y[tr].mean(0)
    if Y.shape[1] <= dim:
        return Z
    n = len(tr)
    w, u = eigh(Z[tr] @ Z[tr].T, subset_by_index=[n - dim, n - 1])
    return Z @ (Z[tr].T @ (u / np.sqrt(w)))


def remove(model, Y, crit=None):
    """Y (1102 or 1000 rows) minus what the covariate behind `model` predicts: cross-fitted on the training rows, whole model on the held-out rows.
    Returns the residual and the held-out R2. Rows outside tr and va are NaN."""
    tr, va, A = model.tr, model.va, Y[model.tr]
    al = model.choose(A, lambda p, j: -((p - A[j]) ** 2).sum())
    R, P = np.full_like(Y, np.nan), model.predict(A, al)
    R[tr], R[va] = A - model.crossfit(A, al), Y[va] - P
    return R, 1 - (R[va] ** 2).sum() / ((Y[va] - A.mean(0)) ** 2).sum(), al


def project(R, tr, va):
    """pca on the rows that exist."""
    Z = np.full((len(R), min(DIM, R.shape[1])), np.nan)
    i = np.concatenate([tr, va])
    Z[i] = pca(R[i], np.arange(len(tr)))
    return Z


def restricted_permutation(fold, rng):
    """Permutation of the training videos inside every fold and quarter."""
    p = np.arange(N_TRAIN)
    for f in range(K):
        for q in range(4):
            i = np.flatnonzero((fold == f) & (QUARTER == q))
            p[i] = rng.permutation(i)
    return p


def motion_features():
    m = np.load(ROOT / "targets/motion.npy").astype(np.float64)
    return (m - m[:N_TRAIN].mean(0)) / (m[:N_TRAIN].std(0) + 1e-9)


def high_pass_leak(sig, fs=100):
    """What the zero-phase 0.1 Hz high-pass of MNE (Hamming FIR, transition 0.1 Hz, length 3.3/0.1 s) adds to the epoch when the signal is `sig` on the epoch and
    zero outside. sig: ... x time (100 Hz, from -0.1 s). The baseline of the epoch is subtracted as in the published data."""
    n = int(3.3 / 0.1 * fs) | 1
    lp, T = firwin(n, 0.05, fs=fs, window="hamming"), sig.shape[-1]
    M = np.array([[lp[n // 2 + i - j] for j in range(T)] for i in range(T)])
    leak = -(sig @ M.T)
    return leak - leak[..., :10].mean(-1, keepdims=True)


__all__ = [n for n in dir() if not n.startswith("_")]
