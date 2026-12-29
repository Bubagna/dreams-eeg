"""Checks before the true pairs. Usage: check_elec.py SUBJECT"""
from elec import *

sub, rng = int(sys.argv[1]), np.random.default_rng(0)
D, S, fold = Data(sub), Subject(sub), folds(seed=100)
tr, va = np.flatnonzero(fold != 0), np.flatnonzero(fold == 0)
print("shared by the two layouts of 64:", len(set(LAYOUTS["spread 64"]) & set(LAYOUTS["posterior 64"])), "| of the 35 channels from the P row backwards in spread 64:", len(set(LAYOUTS["spread 64"]) & (set(LAYOUTS["posterior 32"]) | {NAMES.index(c) for c in ("Pz", "P9", "P10")})))
for w, ab in WINDOWS.items():
    e = D.eyes(w, tr)
    X, x = D.layout_features(w, tr, LAYOUTS["full 127"], False, e)
    old = S.features(*ab, tr, eyes=True)[:N_TRAIN]
    m = average(x, D.trial_video, N_TRAIN)[0]
    print(w, "largest difference from Subject.features", np.abs(X - old).max(), "| mean of the single trials minus averaged version", np.abs(m - X).max(), "| SD", X.std())
    assert np.abs(X - old).max() < 1e-3 and np.abs(m - X).max() < 1e-6
    x0 = D.x[w]
    for k, ch in LAYOUTS.items():  # dropped channels replaced with noise
        if k == "full 127":
            continue
        noisy = rng.normal(0, 1e-4, x0.shape).astype(np.float32)
        noisy[:, ch] = x0[:, ch]
        for ref in (False, True):
            D.x[w] = x0
            a = D.layout_features(w, tr, ch, ref, e)
            D.x[w] = noisy
            b = D.layout_features(w, tr, ch, ref, e)
            assert all(np.array_equal(p, q) for p, q in zip(a, b)), k
    D.x[w] = x0
    print(w, "dropped channels do not enter: all 8 layouts, both references, bit-identical", flush=True)
    Y = np.load(ROOT / "targets/semantic.npy").astype(float)[:N_TRAIN]
    Y2, h = Y.copy(), np.isin(D.row, va)
    Y2[va] = rng.normal(size=Y[va].shape)
    assert np.array_equal(project(Y, tr, va)[tr], project(Y2, tr, va)[tr])
    keep_eye = D.eye
    for k in ("full 127", "spread 64", "posterior 64", "spread 8", "posterior 8"):
        for ref in (False, True):
            D.x[w], D.eye = x0, keep_eye
            a = D.layout_features(w, tr, LAYOUTS[k], ref, D.eyes(w, tr))
            D.x[w], D.eye = x0.copy(), keep_eye.copy()
            D.x[w][h], D.eye[h] = rng.normal(0, 1e-4, x0[h].shape), rng.normal(0, 100, keep_eye[h].shape)
            b = D.layout_features(w, tr, LAYOUTS[k], ref, D.eyes(w, tr))
            t = np.isin(D.trial_video, tr)
            assert np.array_equal(a[0][tr], b[0][tr]) and np.array_equal(a[1][t], b[1][t]) and np.abs(a[0][va] - b[0][va]).max() > 0, (k, ref)
    D.x[w], D.eye = x0, keep_eye
    print(w, "held-out EEG, eyes and targets do not enter the training features", flush=True)
print("subject", sub, "passed")
