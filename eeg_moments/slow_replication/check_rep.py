"""Checks before the true pairs. Usage: check_rep.py leak SUBJECT | reproduce RUN_DIR SUBJECT | permutation"""
from rep import *

mode = sys.argv[1]
if mode == "leak":  # held-out EEG, eyes and targets replaced with noise: the training data of every tested configuration must stay bit-identical
    S, fold, rng = Subject(int(sys.argv[2])), folds(seed=100), np.random.default_rng(0)
    ok = valid_videos(S)
    tr, va = np.flatnonzero((fold != 0) & ok), np.flatnonzero((fold == 0) & ok)
    Y = np.load(ROOT / "targets/semantic.npy").astype(float)[:N_TRAIN]
    Y2 = Y.copy()
    Y2[va] = rng.normal(size=Y[va].shape)
    occ = channel_groups(int(sys.argv[2]))["occipital"]
    conf = {"primary": (*LATE, dict(eyes=True)), "squares": (*LATE, dict(eyes="squares")), "parabola": (*LATE, dict(poly=True, eyes=True)), "occipital": (*LATE, dict(eyes=True, pre=lambda x: x[:, occ])),
            "first second": (0, 1.0, dict(eyes=True)), "before": (-0.1, 0, dict(eyes=True))}

    def everything(S, Y):
        X = {k: S.features(a, b, tr, **o)[:N_TRAIN] for k, (a, b, o) in {**conf, "ocular removed": (*LATE, dict(eyes=True, pre=without_ocular(S, tr)))}.items()}
        X["beyond the tail"] = remove(Model(X["first second"], tr, va, fold[tr]), X["primary"])[0]
        X["eyes"] = S.eye_features(*LATE, tr)[:N_TRAIN]
        X["targets"] = project(Y, tr, va)
        return X

    a = everything(S, Y)
    i = np.isin(S.row, va) | (S.row >= N_TRAIN)
    S.eeg, S.eye = np.array(S.eeg), S.eye.copy()
    S.eeg[i], S.eye[i] = rng.normal(0, 1e-4, S.eeg[i].shape), rng.normal(0, 100, S.eye[i].shape)
    b = everything(S, Y2)
    for k in a:
        d, h = np.abs(a[k][tr] - b[k][tr]).max(), np.abs(a[k][va] - b[k][va]).max()
        print(f"{k:16s} largest change, training videos {d}, held-out videos {h:.2f} (must change)")
        assert d == 0 and h > 0
    S.eeg[:, :, :110], S.eeg[:, :, 300:] = rng.normal(0, 1e-4, S.eeg[:, :, :110].shape), 0
    assert np.array_equal(S.features(*LATE, tr, eyes=True), S.features(*LATE, tr, eyes=True)) and np.array_equal(S.features(*LATE, tr, eyes=True)[:N_TRAIN], b["primary"])
    print("subject", S.sub, "passed; the primary uses no EEG sample outside 1.0-2.9 s")
elif mode == "reproduce":  # against followup.py of 25 Dec
    d, old = Path(sys.argv[2]), Path.home() / f"dreams/runs/eeg_moments_semantic/{Path(sys.argv[2]).name}"
    s, z, f, fz = np.load(d / "scores.npz"), np.load(d / "null.npz"), json.load(open(old / "followup.json")), np.load(old / "followup.npz")
    run = np.load(old / "scores.npz")
    for new, name in {"primary": "eyes removed", "beyond the tail": "eyes removed, minus what 0-1.0 s predicts", "nonlinear eyes": "eyes and squares removed", "occipital": "occipital channels", "frontal": "frontal channels",
                      "temporal": "temporal channels", "mean of the window": "mean of the window", "without its mean": "without its mean"}.items():
        v = np.zeros((5, N_TRAIN))
        for n, a in enumerate(s[new]):
            v[n // K, z["folds"][n // K] == n % K] = diag_pct(a.astype(float))
        print(f"{new:20s} new {v.mean():.4f} old {f[name]['rank']:.4f}  largest difference of one video {np.abs(v - fz[name]).max():.4f}")
        assert abs(v.mean() - f[name]["rank"]) < 1e-3
    for new, name in {"parabola": "sustained poly+eyes | semantic", "eyes alone": "sustained eyes only | semantic", "before the onset": "before eyes | semantic", "first second": "early eyes | semantic"}.items():
        print(f"{new:20s} new {np.mean([diag_pct(a.astype(float)).mean() for a in s[new]]):.4f} old {np.mean([diag_pct(a.astype(float)).mean() for a in run[name]]):.4f}")
    print("largest difference of the permutation null", np.abs(z["primary"] - fz["null"]).max())
else:
    for r in range(5):
        a, b = np.random.default_rng(1000), np.random.default_rng(1000)
        assert all(np.array_equal(permutation(folds(seed=100 + r), a, np.ones(N_TRAIN, bool)), restricted_permutation(folds(seed=100 + r), b)) for _ in range(20))
    # the full leak must agree with the older simulation when the low-pass is irrelevant (slow input)
    t = np.arange(360) / 100 - 0.1
    sig = np.where((t > 0) & (t < 1), np.sin(np.pi * t.clip(0, 1)) ** 2, 0)[None]
    print("permutations identical; late leak of a 1 uV slow bump, old", high_pass_leak(sig)[0, 110:300:40], "new", full_leak(sig)[0, 110:300:40])
