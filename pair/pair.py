"""Shared functions for the PAIR transfer analysis. See notes/pair_transfer_protocol_2026-12-29.md"""
import csv
from pathlib import Path

import numpy as np
from scipy.fft import dct, idct
from scipy.stats import rankdata, t as tdist

DATA, RUN = Path("/srv/projects/DREAMS/data/PAIR"), Path.home() / "dreams/runs/pair_transfer"
SUBS, FS, SKIP, NT = range(1, 21), 200, 3, 47
BANDS = ((4, 8), (8, 13), (13, 30))
CH = [r["name"] for r in csv.DictReader(open(DATA / "metadata/channels.tsv"), delimiter="\t")] if DATA.exists() else []
OCULAR = ("FP1", "FPZ", "FP2", "AF3", "AF4", "F7", "F8")
DIRS = {"WW": ("w", "w"), "RR": ("r", "r"), "WR": ("w", "r"), "RW": ("r", "w")}
BLOCK, TRIAL = np.repeat(np.arange(5), 50), np.tile(np.arange(50), 5)
KEEP = TRIAL >= SKIP


# ---------- features
def band_power(x, lo, hi):
    T = x.shape[-1]
    y = np.concatenate([x[..., ::-1], x, x[..., ::-1]], -1)
    f = np.fft.fftfreq(3 * T, 1 / FS)
    gain = np.exp(-0.5 * (np.clip(np.maximum(lo - f, f - hi), 0, None) / 0.5) ** 2) * (f > 0) * 2
    return np.abs(np.fft.ifft(np.fft.fft(y) * gain))[..., T:2 * T] ** 2


def features(w, r):
    """w (250, 62, 400), r (250, 62, 600) -> dict of (trials, windows, channels[, x bands]) before any normalisation"""
    sd = np.array([np.median(x.std(-1), 0) for x in (w, r)])
    m = np.median(sd, 1, keepdims=True)
    good = ((sd < 5 * m) & (sd > 0.1 * m)).all(0)
    out = {"good": good}
    for c, x in (("w", w), ("r", r)):
        x = (x - x[:, good].mean(1, keepdims=True)) * good[:, None]
        n = x.shape[-1]
        out["V" + c] = x.reshape(250, 62, n // 20, 20).mean(-1).transpose(0, 2, 1).astype(np.float32)
        p = [np.log(band_power(x, *b).reshape(250, 62, n // 100, 100).mean(-1) + 1e-30) * good[:, None] for b in BANDS]
        out["P" + c] = np.stack(p, 1).transpose(0, 3, 1, 2).reshape(250, n // 100, -1).astype(np.float32)
    return out


def load_raw(s, r):
    return [np.load(DATA / f"{c}_cleaned/sub-{s:03}_recording-{r:02}.npy", allow_pickle=False).reshape(250, 62, -1) for c in ("watch", "recall")]


def detrend(y, order=8):
    c = dct(y.reshape(5, 50, -1), axis=1, norm="ortho")
    c[:, :order] = 0
    return idct(c, axis=1, norm="ortho").reshape(y.shape)


def normalise(x, trend=True):
    x = x - np.median(x, 0)
    mad = 1.4826 * np.median(np.abs(x), (0, 1))
    y = np.clip(x / np.where(mad > 0, mad, 1), -5, 5) * (mad > 0)
    return detrend(y) if trend else y - y.mean(0)


def prepare(raw, channels=None, regress=False):
    """raw features of one recording -> normalised features. channels: subset of electrode indices; regress: remove the ocular channels linearly and drop them."""
    o = np.array([CH.index(c) for c in OCULAR])
    out = {}
    for k in ("Vw", "Vr", "Pw", "Pr"):
        x = normalise(raw[k])
        nb = x.shape[-1] // 62
        x = x.reshape(250, x.shape[1], nb, 62)
        if regress:
            rest = np.setdiff1d(np.arange(62), o)
            y = []
            for b in range(nb):
                A, B = x[:, :, b][..., o].reshape(-1, len(o)), x[:, :, b][..., rest].reshape(-1, len(rest))
                y.append((B - A @ np.linalg.lstsq(A, B, rcond=None)[0]).reshape(250, -1, len(rest)))
            x = np.stack(y, 2)
        elif channels is not None:
            x = x[..., channels]
        out[k] = x.reshape(250, x.shape[1], -1).astype(np.float32)
    return out


# ---------- model
def whitener(res, shrink=0.1):
    C = res.T @ res / len(res)
    C = (1 - shrink) * C + shrink * np.trace(C) / len(C) * np.eye(len(C))
    e, v = np.linalg.eigh(C)
    return (v / np.sqrt(e)) @ v.T


def unit(x):
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-9)


def fit(A, B, fam):
    """Whitening and templates from the two training recordings only."""
    res = np.concatenate([((A[fam + c] - B[fam + c]) / np.sqrt(2)).reshape(-1, A[fam + c].shape[-1]) for c in "wr"]).astype(np.float64)
    W = whitener(res)
    return W, {c: unit((A[fam + c] + B[fam + c]) / 2 @ W) for c in "wr"}


def pooled(tmpl, test, tw=slice(None), te=slice(None)):
    """Mean over all window pairs of the correlation: (test trial, template clip)"""
    return test[:, te].mean(1) @ tmpl[:, tw].mean(1).T


def matched(tmpl, test):
    return np.einsum("kwc,jwc->kj", test, tmpl) / tmpl.shape[1]


def ranks(S):
    """(…, 250, 250) -> (…, 5, 47, 47): percentile rank of every candidate of the same block"""
    R = np.stack([S[..., b * 50 + SKIP:b * 50 + 50, b * 50 + SKIP:b * 50 + 50] for b in range(5)], -3)
    return (np.argsort(np.argsort(R, -1), -1) / (NT - 1)).astype(np.float32)


def position_rank(S):
    """rank of the same trial number among the candidates of every other block"""
    v = []
    for a in range(5):
        for b in range(5):
            if a != b:
                q = S[a * 50 + SKIP:a * 50 + 50, b * 50 + SKIP:b * 50 + 50]
                v.append((np.argsort(np.argsort(q, -1), -1) / (NT - 1)).diagonal().mean())
    return float(np.mean(v))


def diag_mean(R, lag=0):
    """lag -1: the candidate shown one trial before the test trial"""
    return np.diagonal(R, lag, -2, -1).mean((-1, -2))


def time_matrix(tmpl, test):
    """rank matrices for every (training window, test window): (tw, te, 5, 47, 47)"""
    out = np.empty((tmpl.shape[1], test.shape[1], 5, NT, NT), np.float32)
    for b in range(5):
        i = slice(b * 50 + SKIP, b * 50 + 50)
        S = np.einsum("kec,jwc->wekj", test[i], tmpl[i], optimize=True)
        out[:, :, b] = np.argsort(np.argsort(S, -1), -1) / (NT - 1)
    return out


def remove_trace(A, B, C, fam):
    """C's recall features minus what C's own watch epochs (V and P) predict; ridge fitted on A and B"""
    X = lambda q: np.concatenate([(q[k].reshape(250, -1) / np.sqrt(q[k][0].size)) for k in ("Vw", "Pw")], 1).astype(np.float64)
    Y = lambda q: q[fam + "r"].reshape(250, -1).astype(np.float64)
    grid = np.logspace(-2, 4, 13)

    def solve(xa, ya, xb):
        K = xa @ xa.T
        e, v = np.linalg.eigh(K)
        G, U = xb @ xa.T @ v, v.T @ ya
        return [G @ (U / (e + a)[:, None]) for a in grid * np.trace(K) / len(K)]
    err = sum(np.array([((Y(q) - z) ** 2).mean() for z in solve(X(p), Y(p), X(q))]) / (Y(q) ** 2).mean() for p, q in ((A, B), (B, A))) / 2
    i = int(np.argmin(err))
    pred = solve(np.r_[X(A), X(B)], np.r_[Y(A), Y(B)], X(C))[i]
    D = dict(C)
    D[fam + "r"] = (Y(C) - pred).reshape(C[fam + "r"].shape).astype(np.float32)
    return D, dict(alpha=float(grid[i]), r2_cv=float(1 - err[i]), r2_test=float(1 - ((Y(C) - pred) ** 2).mean() / (Y(C) ** 2).mean()))


# ---------- labels
def labels():
    rows = list(csv.DictReader(open(DATA / "metadata/stimulus_labels.csv")))
    lex = np.array(sorted(range(250), key=lambda i: str(i + 1)))
    g = lambda c: np.unique([r[c] for r in rows], return_inverse=True)[1]
    inv = np.argsort(lex)
    y = {"20 classes": g("semantic_20class_1based"), "4 classes": g("semantic_4class_0based"), "human": g("human")[inv], "face": g("face")[inv], "fast": g("fast_label"),
         "colour": g("dominant_color_group")[inv], "number": g("number_class_0based")[inv]}
    y |= {"human as released": g("human"), "face as released": g("face")}
    return y


def class_auc(S, Y):
    """S (250, 250) test trial x template clip; Y (perms, 250) labels. AUC averaged over classes, the tested clip always left out. Returns one value per row of Y."""
    S = S[np.ix_(KEEP, KEEP)].astype(np.float64)
    S = S - np.diag(np.diag(S))
    Y, n = Y[:, KEEP], KEEP.sum()
    tot, out = S.sum(1), np.zeros(len(Y))
    C = Y.max() + 1
    for c in range(1 if C == 2 else 0, C):
        M = (Y == c).astype(np.float64)
        N, own = M.sum(1, keepdims=True), M
        a = M @ S.T
        sc = a / (N - own) - (tot - a) / (n - N - (1 - own))
        r = rankdata(sc, axis=1)
        out += ((r * M).sum(1) - N[:, 0] * (N[:, 0] + 1) / 2) / (N[:, 0] * (n - N[:, 0]))
    return out / (1 if C == 2 else C)


# ---------- statistics
def signflip(x, n=20000, seed=1):
    """x (participants, ...) already minus chance; one-sided p of the mean"""
    rng = np.random.default_rng(seed)
    f = rng.choice([-1.0, 1.0], (n, len(x)))
    m = x.mean(0)
    return float((1 + (f @ x / len(x) >= m - 1e-12).sum(0)) / (n + 1))


def local_perms(n, seed=2, size=5):
    rng = np.random.default_rng(seed)
    g = (np.arange(NT) + rng.integers(0, size, (n, 5, 1))) // size
    return np.argsort(g + 0.999 * rng.random((n, 5, NT)), -1)


def clip_perm_null(Rbar, P):
    return Rbar[np.arange(5)[:, None], np.arange(NT), P].mean((-1, -2))


def interval(x):
    h = tdist.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return [float(x.mean() - h), float(x.mean() + h)]


def holm(p):
    p = np.asarray(p, float)
    o, q, m = np.argsort(p), np.empty(len(p)), 0
    for i, j in enumerate(o):
        m = max(m, min(1, p[j] * (len(p) - i)))
        q[j] = m
    return q.tolist()
