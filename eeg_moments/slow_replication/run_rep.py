"""All analyses of the protocol for one subject. Usage: run_rep.py SUBJECT OUT_DIR [dry]   ("dry": shuffled targets, one partition, 100 permutations)

Saves every score matrix (EEG of held-out video x candidate; NaN for left-out videos) and every permutation null; summaries are made by summarise_rep.py.
"""
import time

from rep import *

sub, out, DRY = int(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:] == ["dry"]
assert not (out / "scores.npz").exists(), "already run"
out.mkdir(parents=True, exist_ok=True)
REPEATS, N_PERM = (1, 100) if DRY else (5, 1000)
S, t0 = Subject(sub), time.time()
Y, CAT = np.load(ROOT / "targets/semantic.npy").astype(float)[:N_TRAIN], categories()[0][:N_TRAIN].astype(float)
if DRY:
    p = np.random.default_rng(99).permutation(N_TRAIN)
    Y, CAT = Y[p], CAT[p]
G, scores, labels, null, info = channel_groups(sub), {}, {}, {}, {"alpha": {}, "r2": {}, "gaze": {}}
mean = lambda x: x.mean(-1, keepdims=True)
ALL = np.ones(N_TRAIN, bool)
OK = valid_videos(S)
B, info["preceding"] = preceding(S)
OKB, POS = valid_videos(B), position_features(S)
info["gaze quality"] = gaze_quality(S)
FIXED, info["bad channels (session, index)"] = repaired(S)
info["left out"] = dict(primary=(np.flatnonzero(~OK) + 1).tolist(), preceding=(np.flatnonzero(~OKB) + 1).tolist())
ev, first = evoked_first_second(S)
leak = full_leak(first)
info["leak_uV"] = dict(evoked_sd=float(ev[:, :, 10:110].std() * 1e6), leak_sd_late=float((leak - leak.mean(0))[:, :, 110:300].std() * 1e6), late_mean_sd=float((ev - ev.mean(0))[:, :, 110:300].mean(-1).std() * 1e6))
print(info["gaze quality"], info["bad channels (session, index)"], info["preceding"], info["left out"], info["leak_uV"], f"{time.time() - t0:.0f} s", flush=True)


def held(n, va, s):
    """Score matrix on all 200 held-out videos, NaN where a video is left out."""
    full = np.flatnonzero(folds(seed=100 + n // K) == n % K)
    o, i = np.full((200, 200), np.nan, np.float32), np.searchsorted(full, va)
    o[np.ix_(i, i)] = s
    return o


def evaluate(name, n, X, fold, ok=ALL, target=None, test=False, cats=False):
    """Retrieval (and categories) of one feature matrix; with test=True also the permutation null on partition 0. Returns the model."""
    f = n % K
    tr, va = np.flatnonzero((fold != f) & ok), np.flatnonzero((fold == f) & ok)
    Z = project(Y, tr, va)
    if target is not None:  # simulated leak: video v carries the signal of video target[v]
        Z = Z[target]
    M = Model(X[:N_TRAIN], tr, va, fold[tr])
    s, al = M.retrieval(Z[tr], Z[va])
    scores.setdefault(name, [None] * (REPEATS * K))[n] = held(n, va, s)
    info["alpha"].setdefault(name, []).append(al)
    if cats:
        o = np.full((200, CAT.shape[1]), np.nan)
        o[np.searchsorted(np.flatnonzero(fold == f), va)] = M.labels(CAT[tr], None)[0]
        labels.setdefault(name, [None] * (REPEATS * K))[n] = o
    if test and n < K:
        rng, v, c = np.random.default_rng(1000), np.zeros(N_PERM), np.zeros((N_PERM, CAT.shape[1]))
        for i in range(N_PERM):
            q = permutation(fold, rng, ok)
            v[i] = diag_pct(M.retrieval(Z[q[tr]], Z[q[va]])[0]).mean()
            if cats:
                with np.errstate(all="ignore"):
                    c[i] = np.nan_to_num(auc(M.labels(CAT[q[tr]], None)[0], CAT[q[va]] > 0.5), nan=0.5)
        null[name] = null.get(name, 0) + v / K
        if cats:
            null[name + " | categories"] = null.get(name + " | categories", 0) + c / K
    return M


CONF = {"primary": dict(eyes=True), "nonlinear eyes": dict(eyes="squares"), "parabola": dict(poly=True, eyes=True), "occipital": dict(eyes=True, pre=lambda x: x[:, G["occipital"]]),
        "frontal": dict(eyes=True, pre=lambda x: x[:, G["frontal"]]), "temporal": dict(eyes=True, pre=lambda x: x[:, G["temporal"]]),
        "mean of the window": dict(eyes=True, pre=mean), "without its mean": dict(eyes=True, pre=lambda x: detrend(x, 0))}
TESTED = ("primary", "nonlinear eyes", "parabola", "occipital", "ocular channels removed")
for r in range(REPEATS):
    fold = folds(seed=100 + r)
    q = permutation(fold, np.random.default_rng(500 + r), OK)
    extra = {}
    for g in (1, 5):
        extra[g] = np.zeros((len(S.row), *leak.shape[1:]), np.float32)
        i = S.row < N_TRAIN
        extra[g][i] = g * leak[q[S.row[i]]]
    for f in range(K):
        n = r * K + f
        tr, trb = np.flatnonzero((fold != f) & OK), np.flatnonzero((fold != f) & OKB)
        va = np.flatnonzero((fold == f) & OK)
        for name, o in {**CONF, "ocular channels removed": dict(eyes=True, pre=without_ocular(S, tr))}.items():
            X = S.features(*LATE, tr, **o)
            M = evaluate(name, n, X, fold, OK, test=name in TESTED, cats=name in ("primary", "nonlinear eyes", "occipital"))
            if name == "primary":
                XE = S.features(0, 1.0, tr, eyes=True)
                early = evaluate("first second", n, XE, fold, OK, cats=True)
                R, r2, _ = remove(early, X[:N_TRAIN])
                info["r2"].setdefault("late predicted by the first second", []).append(float(r2))
                evaluate("beyond the tail", n, R, fold, OK, test=True, cats=True)
                if r == 0:  # how much gaze is left in the EEG
                    V = average(S.eye_trials(*LATE, tr)[S.has_eye], S.row[S.has_eye], 1102)[0][:N_TRAIN].reshape(N_TRAIN, 5, -1).mean(-1)
                    for lab, MM in (("after removal", M), ("before removal", Model(S.features(*LATE, tr)[:N_TRAIN], tr, va, fold[tr]))):
                        for c, w in enumerate(("x", "y", "pupil")):
                            A = V[:, c:c + 1]
                            P = MM.predict(A[tr], MM.choose(A[tr], lambda p, j: -((p - A[tr][j]) ** 2).sum()))
                            info["gaze"].setdefault(f"{w} {lab}", []).append(float(np.corrcoef(P[:, 0], A[va, 0])[0, 1]))
        if FIXED is not None:
            evaluate("bad channels repaired", n, FIXED.features(*LATE, tr, eyes=True), fold, OK, test=True)
        evaluate("1.0-1.95", n, S.features(1.0, 1.95, tr, eyes=True), fold, OK)
        evaluate("1.95-2.9", n, S.features(1.95, 2.9, tr, eyes=True), fold, OK)
        evaluate("eyes alone", n, S.eye_features(*LATE, tr), fold, OK, cats=True)
        evaluate("before the onset", n, S.features(-0.1, 0, tr, eyes=True), fold, OK, test=True)
        evaluate("preceding trial", n, B.features(*LATE, trb, eyes=True), fold, OKB, test=True, cats=True)
        evaluate("position alone", n, scale_columns(POS, tr), fold, OK, test=True)
        for g in (1, 5):
            evaluate(f"leak x{g}", n, S.features(*LATE, tr, eyes=True, extra=extra[g]), fold, OK, target=q, test=g == 1)
        print(f"partition {r} fold {f}, {time.time() - t0:.0f} s", flush=True)

np.savez(out / "scores.npz", **{k: np.stack(v) for k, v in scores.items()}, **{k + " | categories": np.stack(v) for k, v in labels.items()})
np.savez(out / "null.npz", folds=np.array([folds(seed=100 + r) for r in range(REPEATS)]), categories=CAT, **null)
json.dump(info, open(out / "info.json", "w"), indent=1)
rank = lambda s: np.mean([diag_pct(a[np.ix_(i, i)].astype(float)).mean() for a in s for i in [np.isfinite(np.diag(a))]])
if DRY:  # shuffled targets: nothing here says anything about the real pairs
    for k, v in scores.items():
        print(f"{k:28s} {rank(v):.3f}", f"null {null[k].mean():.4f} sd {null[k].std():.4f}" if k in null else "")
    for k, v in labels.items():
        print(f"{k:28s} AUC", np.round(np.mean([auc(a[i], CAT[np.flatnonzero(folds(seed=100) == m)][i] > 0.5) for m, a in enumerate(v) for i in [np.isfinite(a[:, 0])]], 0), 3))
print(f"done in {time.time() - t0:.0f} s")
