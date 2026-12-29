"""Layouts and channel-restricted features. The settings of the pipeline come from semantic/sem.py; nothing is tuned here."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "slow_replication"))
from rep import *  # noqa: E402,F403

NAMES = json.load(open(ROOT / "sub-01/info.json"))["eeg"]["ch_names"]
WINDOWS = {"first": (0, 1.0), "late": (1.0, 2.9)}
COUNTS, N_RANDOM = (64, 32, 16, 8), 20
P8 = "O1 Oz O2 PO7 PO3 POz PO4 PO8"
P16 = P8 + " PO9 PO10 P7 P3 P1 P2 P4 P8"
P32 = P16 + " O9 O10 OI1h OI2h POO1 POO2 POO9h POO10h PPO1h PPO2h PPO5h PPO6h PPO9h PPO10h P5 P6"
P64 = P32 + (" Pz P9 P10 CPP1h CPP2h CPP3h CPP4h CPP5h CPP6h TPP7h TPP8h TPP9h TPP10h CPz CP1 CP2 CP3 CP4 CP5 CP6 TP7 TP8 TP9 TP10"
             " CCP1h CCP2h CCP3h CCP4h CCP5h CCP6h TTP7h TTP8h")
LAYOUTS = {
    "spread 64": "Fp1 AF7 AF3 F1 F3 F5 F7 FT7 FC5 FC3 FC1 C1 C3 C5 T7 TP7 CP5 CP3 CP1 P1 P3 P5 P7 P9 PO7 PO3 O1 OI1h Oz POz Pz CPz AFp1 Fp2 AF8 AF4 AFz AFF1h F2 F4 F6 F8 FT8 FC6 FC4 FC2 FCz Cz C2 C4 C6 T8 TP8 CP6 CP4 CP2 P2 P4 P6 P8 P10 PO8 PO4 O2",
    "spread 32": "Fp1 AF3 F7 F3 FC1 FC5 T7 C3 CP1 CP5 P7 P3 Pz PO3 O1 Oz O2 PO4 P4 P8 CP6 CP2 C4 T8 FC6 FC2 F4 F8 AF4 Fp2 AFF1h Cz",
    "spread 16": "Fp1 Fp2 F3 AFF1h F4 T7 C3 Cz C4 T8 P3 Pz P4 O1 Oz O2",
    "spread 8": "Fp1 Fp2 C3 C4 P7 P8 O1 O2",
    "posterior 64": P64, "posterior 32": P32, "posterior 16": P16, "posterior 8": P8}
LAYOUTS = {"full 127": list(range(len(NAMES)))} | {k: sorted(NAMES.index(c) for c in v.split()) for k, v in LAYOUTS.items()}
for _k, _v in LAYOUTS.items():
    assert len(set(_v)) == len(_v) == int(_k.split()[1]), _k
_rng = np.random.default_rng(2026)
RANDOM = {f"random {n} #{i}": sorted(_rng.permutation(len(NAMES))[:n].tolist()) for n in COUNTS for i in range(N_RANDOM)}


class Data(Subject):
    """Training-video trials only; the bins of the two windows are kept in memory."""

    def __init__(self, sub):
        super().__init__(sub)
        assert json.load(open(ROOT / f"sub-{sub:02}/info.json"))["eeg"]["ch_names"] == NAMES
        i = np.flatnonzero(self.row < N_TRAIN)
        self.x = {w: np.nan_to_num(bins(self.eeg, *ab).mean(-1).astype(np.float32))[i] for w, ab in WINDOWS.items()}
        self.eeg = None
        self.row, self.ses, self.eye, self.has_eye = self.row[i], self.ses[i], self.eye[i], self.has_eye[i]
        self.t = self.t.iloc[i].reset_index(drop=True)
        self.trial_video = self.row[self.has_eye]
        assert len(np.unique(self.trial_video)) == N_TRAIN

    def eyes(self, w, tr):
        """What both eye steps need; no EEG channel is involved, so it is shared by all layouts of one fold."""
        f = np.isin(self.row, tr) & self.has_eye
        E = self.eye_trials(*WINDOWS[w], tr)
        C = E[f].T @ E[f]
        C[np.diag_indices(len(C))] += 0.01 * f.sum()
        Eh = E[self.has_eye]
        V = average(Eh, self.trial_video, N_TRAIN)[0]
        mu = V[tr].mean(0)
        D = np.linalg.svd(V[tr] - mu, full_matrices=False)[2][:50].T
        one = lambda a: np.c_[np.ones(len(a)), (a - mu) @ D]
        return dict(E=E, f=f, C=C, G=one(V), g=one(Eh))

    def layout_features(self, w, tr, ch, average_reference, e):
        """Features of the retained channels only. Returns the video means (as Subject.features(eyes=True)) and the same linear steps applied to every single trial."""
        x = self.x[w][:, ch]
        if average_reference:
            x = x - x.mean(1, keepdims=True)
        ok, out = np.isin(self.row, tr), np.empty_like(x)
        for s in range(1, 9):
            i = np.flatnonzero(self.ses == s)
            z, j = x[i].astype(np.float64), ok[i]
            z = np.clip((z - z[j].mean(0)) / (z[j].std(0) + 1e-12), -5, 5)
            z = np.einsum("cd,idt->ict", whitener(z[j], 0.1), z, optimize=True)
            out[i] = np.clip((z - z[j].mean(0)) / z[j].std(0), -5, 5)
        x, f = out.reshape(len(out), -1), e["f"]
        x = (x - (e["E"] @ np.linalg.solve(e["C"], e["E"][f].T @ x[f])).astype(np.float32))[self.has_eye]
        X = average(x, self.trial_video, N_TRAIN)[0]
        W = np.linalg.lstsq(e["G"][tr], X[tr], rcond=None)[0]
        return X - e["G"] @ W, x - e["g"] @ W


def trial_pct(S, right):
    """Percentile rank of candidate right[i] for every row i, ties half."""
    d = S[np.arange(len(S)), right][:, None]
    return ((S < d).sum(1) + 0.5 * ((S == d).sum(1) - 1)) / (S.shape[1] - 1)


class Decoder(Model):
    """Model of sem.py for averaged videos, plus the same ridge applied to single trials of held-out videos with its own alpha."""

    def __init__(self, X, x, video, tr, va, inner):
        super().__init__(X, tr, va, inner)
        self.pick = np.flatnonzero(np.isin(video, va))
        self.right = np.searchsorted(va, video[self.pick])
        self.b = self.outer.basis(x[self.pick])
        self.single = []
        for i, j, m, _ in self.parts:
            k = np.flatnonzero(np.isin(video, tr[j]))
            r = np.searchsorted(tr[j], video[k])
            self.single.append((i, j, m, m.basis(x[k]), r, 1 / np.bincount(r)[r] / len(j)))

    def one_viewing(self, A, C):
        """Score matrix single trial x candidate, and alpha chosen on single trials of the inner held-out videos (every video has the same weight)."""
        v = np.zeros(len(ALPHAS))
        for i, j, m, B, r, w in self.single:
            my, S, T = A[i].mean(0), m.v.T @ (A[i] - A[i].mean(0)), unit(A[j]).T
            for k, al in enumerate(ALPHAS):
                v[k] += (trial_pct(unit((B / (m.w + al * m.scale)) @ S + my) @ T, r) * w).sum()
        al = ALPHAS[int(v.argmax())]
        return unit(self.b @ self.outer.coef(A, al) + self.outer.my) @ unit(C).T, al
