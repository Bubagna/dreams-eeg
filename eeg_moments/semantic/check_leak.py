"""Replace the EEG, the eye signals and the targets of the held-out videos with noise: nothing that belongs to the training videos may change. Usage: check_leak.py SUBJECT"""
import sys

from sem import *

S = Subject(int(sys.argv[1]))
fold = folds(seed=100)
tr, va = np.flatnonzero(fold != 0), np.flatnonzero(fold == 0)
Y, MOT, rng = np.load(ROOT / "targets/semantic.npy").astype(float)[:N_TRAIN], motion_features()[:N_TRAIN], np.random.default_rng(0)
assert np.isin(S.row[np.isin(S.row, tr)], va).sum() == 0
for a, b, o in ((0, 1.0, {}), (1.0, 2.9, dict(poly=True, eyes=True))):
    X = S.features(a, b, tr, **o)
    M = remove(Model(MOT, tr, va, fold[tr]), Y)[0]
    eeg, eye = S.eeg, S.eye
    i = np.isin(S.row, va) | (S.row >= N_TRAIN)
    S.eeg, S.eye = np.array(eeg), eye.copy()
    S.eeg[i] = rng.normal(0, 1e-4, S.eeg[i].shape)
    S.eye[i] = rng.normal(0, 100, S.eye[i].shape)
    Y2 = Y.copy()
    Y2[va] = rng.normal(size=Y[va].shape)
    X2 = S.features(a, b, tr, **o)
    M2 = remove(Model(MOT, tr, va, fold[tr]), Y2)[0]
    print((a, b), o, "largest change, training videos: EEG", np.abs(X2[tr] - X[tr]).max(), "targets", np.abs(M2[tr] - M[tr]).max(),
          "(held-out videos, must change:", round(np.abs(X2[va] - X[va]).max(), 2), round(np.abs(M2[va] - M[va]).max(), 2), ")", flush=True)
    assert np.array_equal(X2[tr], X[tr]) and np.array_equal(M2[tr], M[tr])
    S.eeg, S.eye = eeg, eye
# the parabola and the window use only their own bins
S.eeg = np.array(S.eeg)
X = S.features(1.0, 2.9, tr, poly=True)
S.eeg[:, :, :110] = rng.normal(0, 1e-4, S.eeg[:, :, :110].shape)
S.eeg[:, :, 300:] = 0
assert np.array_equal(X, S.features(1.0, 2.9, tr, poly=True))
print("features of 1.0-2.9 s do not use any sample outside the window")
