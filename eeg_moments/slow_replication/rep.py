"""Additions to semantic/sem.py for the replication: controls without parabola, and the simulation of a pure tail. Nothing of the primary pipeline is redefined here."""
import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "semantic"))
from sem import *  # noqa: E402,F403
from emd import FRONTAL, OCCIPITAL, channel_group  # noqa: E402

LATE = (1.0, 2.9)


def channel_groups(sub):
    names = json.load(open(ROOT / f"sub-{sub:02}/info.json"))["eeg"]["ch_names"]
    g = {"occipital": channel_group(names, OCCIPITAL), "frontal": channel_group(names, FRONTAL), "temporal": channel_group(names, ("T", "TP", "FT", "TTP", "FTT"))}
    return {k: [v[i] for i in np.linspace(0, len(v) - 1, 18).round().astype(int)] for k, v in g.items()}


OCULAR = ("Fp1", "Fp2", "AFp1", "AFp2", "AF7", "AF8", "F9", "F10")


def without_ocular(S, tr):
    """`pre` for features(): the eight channels next to the eyes are regressed out of the others (same instant, one regression per session, fitted on training trials) and dropped. Needs no eye tracker."""
    names = json.load(open(ROOT / f"sub-{S.sub:02}/info.json"))["eeg"]["ch_names"]
    o = [names.index(c) for c in OCULAR]
    rest, ok = np.setdiff1d(np.arange(len(names)), o), np.isin(S.row, tr)

    def f(x):
        y = x[:, rest].astype(np.float64)
        for s in range(1, 9):
            i, j = S.ses == s, ok & (S.ses == s)
            mu, my = x[j][:, o].mean((0, 2), keepdims=True, dtype=np.float64), y[j].mean((0, 2), keepdims=True)
            a, b = x[j][:, o] - mu, y[j] - my
            W = np.linalg.solve(np.einsum("ict,idt->cd", a, a), np.einsum("ict,idt->cd", a, b))
            y[i] -= np.einsum("cd,ict->idt", W, x[i][:, o] - mu)
        return y.astype(np.float32)
    return f


def gaze_quality(S):
    """Correlation over single trials between mean gaze and the EEG next to the eyes in the late window, median over sessions: low if the gaze signal is poor. Uses no target."""
    names = json.load(open(ROOT / f"sub-{S.sub:02}/info.json"))["eeg"]["ch_names"]
    x, c = S.trials(*LATE).mean(-1), names.index
    ok = S.has_eye & (S.row < N_TRAIN)
    g = np.nanmean(S.eye[:, :, 55:150], -1)  # 50 Hz from -0.1 s
    sig = {"x with F10 - F9": (g[:, 0], x[:, c("F10")] - x[:, c("F9")]), "y with Fp1 + Fp2": (g[:, 1], x[:, c("Fp1")] + x[:, c("Fp2")])}
    out = {}
    for k, (a, b) in sig.items():
        v = []
        for s in range(1, 9):
            i = ok & (S.ses == s) & np.isfinite(a)
            v.append(np.corrcoef(a[i].argsort().argsort(), b[i].argsort().argsort())[0, 1])
        out[k] = float(np.median(v))
    sd = [np.nanstd(g[ok & (S.ses == s)], 0) for s in range(1, 9)]
    out["SD of mean gaze over trials (x, y, pupil), median over sessions"] = np.median(sd, 0).tolist()
    out["missing samples"] = float(np.isnan(S.eye[ok]).mean())
    out["training trials without eye data"] = int(((S.row < N_TRAIN) & ~S.has_eye).sum())
    return out


def repaired(S, limit=5):
    """Copy of S in which a channel whose SD in a session is more than `limit` times the median channel is replaced by the mean of the four channels closest to it in the other sessions. None if there is none."""
    ok, bad = S.row < N_TRAIN, []
    sd = np.array([np.std(np.asarray(S.eeg[np.flatnonzero(ok & (S.ses == s))]), axis=(0, 2)) for s in range(1, 9)])
    for s, c in zip(*np.nonzero(sd > limit * np.median(sd, 1, keepdims=True))):
        bad.append((int(s) + 1, int(c)))
    if not bad:
        return None, bad
    R = copy.copy(S)
    R.eeg = np.array(S.eeg)
    for s, c in bad:
        good = np.flatnonzero(ok & ~np.isin(S.ses, [b[0] for b in bad]))
        x = S.eeg[good][:, :, 110:300].mean(-1)
        r = np.corrcoef(x.T)[c]
        r[[b[1] for b in bad if b[0] == s]] = -1
        i = np.flatnonzero(S.ses == s)
        R.eeg[i, c] = S.eeg[i][:, np.argsort(-r)[:4]].mean(1)
    return R, bad


def permutation(fold, rng, valid):
    """restricted_permutation of sem.py (identical draws); videos that are not valid are skipped in the permuted order."""
    p = np.arange(N_TRAIN)
    for f in range(K):
        for q in range(4):
            i = np.flatnonzero((fold == f) & (QUARTER == q))
            o = rng.permutation(i)
            p[i[valid[i]]] = o[valid[o]]
    return p


def valid_videos(S):
    return np.bincount(S.row[S.has_eye & (S.row < N_TRAIN)], minlength=N_TRAIN) > 0


def preceding(S, back=3):
    """Every training trial gets EEG and eyes of the nearest earlier kept training trial of the same run, at most `back` trials before."""
    t, where = S.t, {}
    ses, run, tr = (t[c].to_numpy() for c in ("session", "run", "trial"))
    for i in np.flatnonzero(S.row < N_TRAIN):
        where[ses[i], run[i], tr[i]] = i
    pairs = [(i, next((where[ses[i], run[i], tr[i] - b] for b in range(1, back + 1) if (ses[i], run[i], tr[i] - b) in where), -1)) for i in np.flatnonzero(S.row < N_TRAIN)]
    i, j = np.array([p for p in pairs if p[1] >= 0]).T
    o = np.argsort(j, kind="stable")  # sorted source rows, so that the memory map is read in order; sessions stay contiguous
    i, j = i[o], j[o]
    R = copy.copy(S)
    R.eeg, R.eye, R.has_eye, R.row, R.ses = np.asarray(S.eeg[j]), S.eye[j], S.has_eye[j], S.row[i], S.ses[i]
    assert (R.ses == S.ses[j]).all() and (tr[j] < tr[i]).all() and (run[i] == run[j]).all()
    return R, dict(trials=len(i), dropped=len(pairs) - len(i), distance={int(b): int(n) for b, n in zip(*np.unique(tr[i] - tr[j], return_counts=True))}, same_video=float((S.row[i] == S.row[j]).mean()))


def position_features(S):
    """Session and run (one-hot), trial number, its square, number of kept trials: mean over the trials that the primary uses."""
    i = np.flatnonzero(S.has_eye & (S.row < N_TRAIN))
    ses, run, tr = (S.t[c].to_numpy()[i] for c in ("session", "run", "trial"))
    x = np.c_[np.eye(128)[(ses - 1) * 16 + run - 1], tr / 66, (tr / 66) ** 2]
    X, n = average(x, S.row[i], N_TRAIN)
    return np.c_[X, n]


def scale_columns(X, tr):
    return (X - X[tr].mean(0)) / (X[tr].std(0) + 1e-9)


def full_leak(sig, fs=100):
    """What 0.1 Hz high-pass, 40 Hz low-pass (both zero phase, MNE lengths) and baseline subtraction turn `sig` (zero outside the first second) into on the epoch, minus sig itself."""
    T = sig.shape[-1]
    n = int(3.3 / 0.1 * fs) | 1
    lag = np.arange(-T, T + 1)
    hp = -firwin(n, 0.05, fs=fs, window="hamming")[n // 2 + lag]
    hp[T] += 1
    h = np.convolve(hp, firwin(33, 45, fs=fs, window="hamming"), mode="same")
    M = np.array([[h[T + i - j] for j in range(T)] for i in range(T)])
    y = sig @ M.T
    return y - y[..., :10].mean(-1, keepdims=True) - sig


def evoked_first_second(S):
    ev = np.zeros((N_TRAIN, S.eeg.shape[1], S.eeg.shape[2]))
    for v in range(N_TRAIN):
        ev[v] = np.nan_to_num(S.eeg[np.flatnonzero(S.row == v)]).mean(0)
    w = np.zeros(S.eeg.shape[2])
    w[10:110] = 1
    w[100:110] = 0.5 + 0.5 * np.cos(np.pi * np.arange(10) / 10)
    return ev, ev * w


class Tail:
    """Simulated subject whose late signal is only a linear function of the true first second. Uses no target."""

    def __init__(self, S, n_comp=200):
        self.S, tr = S, np.flatnonzero(S.row < N_TRAIN)
        self.idx, row, ses = tr, S.row[tr], S.ses[tr]
        x = np.nan_to_num(bins(S.eeg, 0, 2.9).mean(-1).astype(np.float32))[tr]
        for s in range(1, 9):
            i = ses == s
            z = np.clip((x[i] - x[i].mean(0)) / (x[i].std(0) + 1e-12), -5, 5).astype(np.float64)
            z = np.einsum("cd,idt->ict", whitener(z, 0.1), z)  # as in features(): without it the largest components are drift and the content is lost
            x[i] = z - z.mean(0)
        half = np.zeros(len(row), int)
        for q in range(4):
            u = np.unique(ses[row // 250 == q])
            assert len(u) == 2, u
            half[ses == u[1]] = 1
        flat = x.reshape(len(x), -1).astype(np.float64)
        shape = x.shape[1:]
        early = np.broadcast_to(np.arange(shape[1]) < 20, shape).ravel()
        m, n = average(flat, row, N_TRAIN)
        (A, na), (B, nb) = (average(flat, row, N_TRAIN, np.flatnonzero(half == h)) for h in (0, 1))
        two = (na > 0) & (nb > 0)
        odd = np.arange(N_TRAIN) % 2 == 1
        c = lambda z: z - z[two].mean(0)
        E, EA, EB = c(m[:, early]), c(A[:, early]), c(B[:, early])
        V = np.linalg.svd(E[odd], full_matrices=False)[2][:n_comp].T
        j = two & ~odd
        r = np.array([np.corrcoef(a, b)[0, 1] for a, b in zip((EA[j] @ V).T, (EB[j] @ V).T)]).clip(0, 1)
        self.reliability = 2 * r / (1 + r)
        keep = self.reliability > 0
        shrink = np.sqrt(self.reliability[keep])
        V = V[:, keep]
        # signal relation between early and late from different sessions, so that shared drift of one trial does not enter
        P, L = np.r_[EA[two] @ V, EB[two] @ V], np.r_[c(B[:, ~early])[two], c(A[:, ~early])[two]]
        C = P.T @ P
        W = np.linalg.solve(C + 0.01 * np.trace(C) / len(C) * np.eye(len(C)), P.T @ L)
        z = (E @ V) * shrink
        self.signal = np.zeros((N_TRAIN, len(early)))
        self.signal[:, early], self.late = z @ V.T, z @ W
        self.early, self.shape, self.row, self.ses = early, shape, row, ses
        k = n[row]
        self.noise = (flat - m[row]) * np.sqrt(k / np.maximum(k - 1, 1))[:, None]

    def subject(self, early, late, seed):
        """Real residual epochs (with their own eye signals) are dealt at random to the videos of the same session."""
        rng, row, S = np.random.default_rng(seed), self.row.copy(), copy.copy(self.S)
        for s in range(1, 9):
            i = np.flatnonzero(self.ses == s)
            row[i] = row[rng.permutation(i)]
        sig = early * self.signal
        sig[:, ~self.early] = late * self.late
        x = (self.noise + sig[row]).reshape(len(row), *self.shape).astype(np.float32)
        S.eeg = np.concatenate([np.zeros((*x.shape[:2], 10), np.float32), np.repeat(x, 5, -1)], -1)  # 100 Hz from -0.1 s, constant inside every bin
        S.row, S.ses, S.eye, S.has_eye = row, self.ses, self.S.eye[self.idx], self.S.has_eye[self.idx]
        return S
