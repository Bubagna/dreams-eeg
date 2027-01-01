"""Ridge decoder: EEG of 0-1 s after each picture frame (64 channels x 26 lags) to the SigLIP 2 embedding of that frame.

Leave one episode out over S09E01-08. Inside the seven training episodes, a second leave-one-out chooses penalty, number of picture dimensions and
whether the 8 frames of a clip are averaged or compared in order, by the mean rank within the episode.

Usage: ridge.py main | control | scan PERSON | more | sound
"""
import sys
import time
from itertools import combinations

import numpy as np
from scipy.linalg import eigh
from scipy.signal import butter, sosfiltfilt

from base import (FS, NC, NF, N_OLD, N_RIGHT, RUNS, S7_SHIFT, S9, draws, eeg, envelope, frame_time, frames, line, loudness, pct_rank, report, save,
                  sound_time)

LAGS = np.arange(0, 101, 4)
ALPHAS, DIMS, LEVELS = (0.01, 0.1, 1.0, 10.0, 100.0), (8, 32, 128), ("mean", "seq")
SOURCES = ("new1", "sub02", "sub06")
low = butter(4, 11, fs=FS, output="sos")


def position_hat():
    """Smoother on the position in the episode: ridge on 25 bumps, as in train_ridge.py."""
    t = (np.arange(NC) + 0.5) / NC
    x = np.exp(-0.5 * ((t[:, None] - np.linspace(0, 1, 25)) / 0.03) ** 2)
    x = x - x.mean(0)
    G = x.T @ x
    return x @ np.linalg.solve(G + np.trace(G) / 25 * np.eye(25), x.T) + 1 / NC


H = position_hat()


class Space:
    """Picture space of the training episodes: centred per episode, position in the episode removed, principal directions scaled by sd^-1/2."""

    def __init__(self, train, depos=True):
        C = [t - t.mean((0, 1)) for t in train]
        self.template = H @ np.mean([c.mean(1) for c in C], 0) if depos else np.zeros((NC, train[0].shape[-1]))
        A = sum(c.reshape(-1, c.shape[-1]).T @ c.reshape(-1, c.shape[-1]) for c in C) / (len(C) * NC * NF)
        k = min(max(DIMS), len(A))
        w, v = eigh(A, subset_by_index=[len(A) - k, len(A) - 1])
        self.P = v[:, ::-1] * np.maximum(w[::-1], 1e-12) ** -0.25

    def __call__(self, Y, d=None):
        Y = Y - Y.mean((0, 1)) - self.template[:, None]
        return Y @ self.P[:, :d]


def lagged(x, t):
    """frame x (channel * lag), centred over the episode."""
    i = np.round(t.ravel()[:, None] * FS).astype(int) + LAGS
    X = x[:, i % x.shape[1]].transpose(1, 0, 2).reshape(t.size, -1)
    return X - X.mean(0)


def similarity(p, y, level):
    """p, y: (clip * frame) x dim, any leading axes of p are kept outside."""
    p, y = p.reshape(NC, NF, -1), y.reshape(NC, NF, -1)
    p, y = (p.mean(1), y.mean(1)) if level == "mean" else (p.reshape(NC, -1), y.reshape(NC, -1))
    p, y = p - p.mean(0), y - y.mean(0)
    u = lambda v: v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-12)
    return u(p) @ u(y).T


class Targets:
    """Picture (or sound) targets of all episodes, with the spaces of all the training sets needed by the nested loop."""

    def __init__(self, Y, test=S9, extra=()):
        self.Y, self.test, self.extra = Y, list(test), list(extra)
        self.dims = sorted({min(d, next(iter(Y.values())).shape[-1]) for d in DIMS})
        self.space = {}
        for out in [(e,) for e in self.test] + list(combinations(self.test, 2)):
            self.space[out] = Space([Y[e] for e in self.test + self.extra if e not in out])

    def centred(self, e):
        return (self.Y[e] - self.Y[e].mean((0, 1))).reshape(NC * NF, -1)


def nested(X, T, detail=False):
    """X: episode -> frame x feature. Returns episode x clip x clip similarity of the held-out episodes and the choices."""
    eps = T.test + T.extra
    G = {e: X[e].T @ X[e] for e in eps}
    B = {e: X[e].T @ T.centred(e) for e in eps}
    Xc = {e: X[e].reshape(NC, NF, -1).sum(1) for e in eps}
    grid = [(a, d, l) for a in ALPHAS for d in T.dims for l in LEVELS]

    def predict(out, tests):
        tr = [e for e in eps if e not in out]
        sp = T.space[out if out in T.space else out[::-1]]
        w, V = eigh(sum(G[e] for e in tr), driver="evd", overwrite_a=True, check_finite=False)
        XY = sum(B[e] for e in tr) - sum(Xc[e] for e in tr).T @ sp.template
        q = V.T @ (XY @ sp.P)
        res = {}
        for e in tests:
            XV, y = X[e] @ V, sp(T.Y[e]).reshape(NC * NF, -1)
            for a in ALPHAS:
                p = XV @ (q / (w + a * w.mean())[:, None])
                for d in T.dims:
                    for l in LEVELS:
                        res[e, (a, d, l)] = similarity(p[:, :d], y[:, :d], l)
        return res

    diag = lambda S: float(np.diagonal(pct_rank(S)).mean())
    inner = {}
    for a, b in combinations(T.test, 2):
        for (e, g), S in predict((a, b), (a, b)).items():
            inner[(b if e == a else a), e, g] = diag(S)  # outer episode left out, inner episode, setting
    S, chosen = [], []
    for o in T.test:
        score = [np.mean([inner[o, e, g] for e in T.test if e != o]) for g in grid]
        g = grid[int(np.argmax(score))]
        chosen.append([*g, round(float(max(score)), 4)])
        S.append(predict((o,), (o,))[o, g])
    return np.array(S), chosen


def signals(source, eps, drop_sound=False):
    out = {}
    for e in eps:
        x = eeg(source, e).astype(np.float64)
        if drop_sound:
            x = without_sound(x, e)
        out[e] = sosfiltfilt(low, x, axis=1)
    return out


def without_sound(x, ep):
    """Regress loudness and its rises, -0.5 to 1 s, out of the EEG of the episode."""
    n = x.shape[1]
    v = np.interp(np.arange(n) / FS, (np.arange(54000) + 0.5) / 50, envelope(ep))
    bp = butter(2, (0.5, 11), "band", fs=FS, output="sos")
    R = []
    for u in (v, np.maximum(np.gradient(v), 0)):
        u = sosfiltfilt(bp, u)
        R += [np.roll(u / u.std(), k) for k in range(-50, 101, 4)]
    R = np.array(R)
    return x - np.linalg.solve(R @ R.T + 1e-3 * n * np.eye(len(R)), R @ x.T).T @ R


def decode(sources, T, t, eps=None, drop_sound=False, sig=None):
    S, C = [], []
    for s in sources:
        t0 = time.time()
        sg = sig[s] if sig else signals(s, T.test + T.extra, drop_sound)
        a, c = nested({e: lagged(sg[e], t) for e in T.test + T.extra}, T)
        S.append(a), C.append(c)
        print(f"   {s}: {time.time() - t0:.0f} s, choices {c}", flush=True)
    return np.array(S), C


def group(S):
    """One decoder of the whole group: similarities of the persons, standardised per EEG clip, added."""
    z = (S - S.mean(-1, keepdims=True)) / S.std(-1, keepdims=True)
    return z.mean(0, keepdims=True)


if __name__ == "__main__":
    mode, res = sys.argv[1], {}

    def add(name, S, C=None, keep=False):
        res[name] = {**report(S), "choices": C}
        print(line(name, res[name]), flush=True)
        if keep:
            np.save(RUNS / f"S_ridge_{name.replace(' ', '_').replace(',', '')}.npy", S.astype(np.float32))
        save(f"ridge_{mode}{'_' + sys.argv[2] if len(sys.argv) > 2 else ''}.json", res)

    if mode == "control":  # sound first: no pictures are read
        T = Targets({e: loudness(e) for e in S9})
        for name, src in (("loudness", SOURCES), ("loudness sub01 raw", ("sub01",))):
            S, C = decode(src, T, sound_time())
            add(name, S, C, True)
            if len(src) > 1:
                add(name + ", group decoder", group(S))
        sys.exit()
    Y = {e: frames(e) for e in S9}
    if mode == "main":
        T = Targets(Y)
        for name, N in (("right clock", N_RIGHT), ("old clock", N_OLD)):
            S, C = decode(SOURCES, T, frame_time(N))
            add(name, S, C, True)
            add(name + ", group decoder", group(S))
            S, C = decode(("sub01",), T, frame_time(N))
            add(name + ", sub01 raw", S, C, True)
    if mode == "sound":
        T = Targets(Y)
        S, C = decode(SOURCES, T, frame_time(), drop_sound=True)
        add("right clock, sound removed", S, C, True)
        add("right clock, sound removed, group decoder", group(S))
    if mode == "scan":
        T, s = Targets(Y), sys.argv[2]
        sig = {s: signals(s, S9)}
        for lag in np.arange(-10, 10.01, 0.5):
            S, C = decode((s,), T, frame_time(N_RIGHT, lag), sig=sig)
            add(f"lag {lag:+.2f}", S, C)
        for N in np.arange(92, 98.01, 0.25):
            S, C = decode((s,), T, frame_time(N), sig=sig)
            add(f"N {N:.2f}", S, C)
    if mode == "more":
        extra = list(S7_SHIFT)
        T0, T1 = Targets(Y), Targets({**Y, **{e: frames(e) for e in extra}}, extra=extra)
        src = ("new1", "sub02")
        S0, C0 = decode(src, T0, frame_time())
        S1, C1 = decode(src, T1, frame_time())
        add("7 episodes", S0, C0)
        add("7 episodes + 5 of Season 7", S1, C1, True)
