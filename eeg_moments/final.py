"""Test on the 102 test videos with everything frozen. Usage: final.py SUBJECT OUT_DIR [fast]   (refuses to overwrite OUT_DIR/results.json)
"fast" shortens the loops; used only on subject 99, whose test labels are scrambled (scramble.py), to check that the code runs.

Settings come from RUNS/frozen.json, chosen on the training videos of subject 1 and used unchanged for every subject.
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

import net
from emd import (FRONTAL, N_TEST, N_TRAIN, OCCIPITAL, RUNS, Ridge, Space, average, boot, channel_group, label_test, paired, pct, pick_reps, ranks,
                 report, show, unit)
from enc_cv import inputs, split
from features import EEG, WINDOWS, Eye, targets, video_mean

SEEDS, REPS = [0, 1, 2, 3, 4], [1, 2, 4, 6, 12]
SILENT = [int(v) for v in "8 14 40 207 211 230 232 374 385 392 406 478 487 491 493 501 516 533 551 552 567 593 611 660 718 812 828 916 947 950 963 1000".split()]
sub, out = int(sys.argv[1]), Path(sys.argv[2])
FAST = sys.argv[3:] == ["fast"]
assert not FAST or sub == 99
assert not (out / "results.json").exists(), "this subject was already tested"
out.mkdir(parents=True, exist_ok=True)
text = (RUNS / "frozen.json").read_text()
frozen = json.loads(text)
print("subject", sub, "frozen.json sha256", hashlib.sha256(text.encode()).hexdigest(), flush=True)
e, eye, Y = EEG(sub), Eye(sub), targets()
TR, TE = np.arange(N_TRAIN), np.arange(N_TRAIN, N_TRAIN + N_TEST)
res, saved, t0 = {}, {}, time.time()


def keep(name, score):
    res[name], saved[name] = report(score), score.astype(np.float32)
    print(show(name, res[name]), flush=True)


def save():
    json.dump(res, open(out / "partial.json", "w"), indent=1)


def section(title):
    print(f"\n## {title} ({time.time() - t0:.0f} s)", flush=True)
    save()


test_ids = lambda row: np.flatnonzero(row >= N_TRAIN)


def by_reps(name, P, row, C, draws=200):
    """P: prediction per trial of the test videos (rows of `row`), averaged over k random trials; ranks averaged over draws."""
    rng, vids = np.random.default_rng(1), [np.flatnonzero(row == v) for v in TE]
    for k in REPS:
        R, t1, t5 = np.zeros((N_TEST, N_TEST)), [], []
        for _ in range(draws):
            q = np.stack([P[rng.permutation(i)[:k]].mean(0) for i in vids])
            r = ranks(unit(q) @ C.T)
            R += r / draws
            t1.append((np.diag(r) <= 1).mean()), t5.append((np.diag(r) <= 5).mean())
        o = label_test(R)
        o.update(ci=boot(pct(np.diag(R), N_TEST)), top1=float(np.mean(t1)), top5=float(np.mean(t5)), ranks=np.diag(R).tolist())
        res[f"{name} | {k} repetitions"] = o
        print(f"{name} {k:2d} repetitions: rank {o['pct']:.3f} [{o['ci'][0]:.3f}, {o['ci'][1]:.3f}] p {o['p']:.4f} top1 {o['top1']:.3f} top5 {o['top5']:.3f}", flush=True)


# ---------------------------------------------------------------- 1. identity of the video, no stimulus features
section("identity of the test videos, odd against even sessions")


def identity(name, x, row, session, half):
    A, B = (average(x, row, N_TRAIN + N_TEST, np.flatnonzero((row >= N_TRAIN) & (half(session) == h)))[0][N_TRAIN:] for h in (0, 1))
    A, B = unit(A - A.mean(0)), unit(B - B.mean(0))
    a, b = ranks(A @ B.T), ranks(B @ A.T)
    R = (a + b) / 2
    o = label_test(R)
    o.update(ci=boot(pct(np.diag(R), N_TEST)), top1=float(((np.diag(a) <= 1).mean() + (np.diag(b) <= 1).mean()) / 2), ranks=np.diag(R).tolist())
    res["identity | " + name] = o
    print(f"{name:34s} rank {o['pct']:.3f} [{o['ci'][0]:.3f}, {o['ci'][1]:.3f}] p {o['p']:.4f} top1 {o['top1']:.3f}", flush=True)


odd, first, ses = lambda s: s % 2, lambda s: (s > 4).astype(int), e.t.session.to_numpy()
groups = {"occipital": channel_group(e.names, OCCIPITAL), "frontal": channel_group(e.names, FRONTAL)}
m = min(map(len, groups.values()))
groups = {k: [v[i] for i in np.linspace(0, len(v) - 1, m).round().astype(int)] for k, v in groups.items()}
res["channel groups"] = {k: [e.names[i] for i in v] for k, v in groups.items()}
print(res["channel groups"])
x = e.trials(0.1, 0, 348, 4)
identity("EEG 0-3.5 s, odd/even", x, e.row, ses, odd)
identity("EEG 0-3.5 s, first/second half", x, e.row, ses, first)
identity("EEG before the onset", e.trials(0.1, -10, 0, 2), e.row, ses, odd)
identity("eyes 0-3.5 s, odd/even", eye.trials(0, 348, 4), eye.row, eye.t.session.to_numpy(), odd)
for k, ch in groups.items():
    identity(f"EEG {k}", e.trials(0.1, 0, 348, 4, ch), e.row, ses, odd)

# ---------------------------------------------------------------- 2. linear model
section("ridge")


def linear(source, cfg, target, window=None, channels=None):
    """Fit on the averages of the training videos; returns the model parts needed for single trials as well."""
    a, b = window or WINDOWS[cfg["window"]]
    step = cfg["step"] if (b - a) >= 4 * cfg["step"] else 2
    x = source.trials(cfg["whiten"], a, b, step, channels) if source is e else source.trials(a, b, step)
    X = video_mean(x, source.row)
    M, S = Ridge(X[TR]), Space(Y[target][TR], cfg["dim"], cfg["power"])
    A, C = S(Y[target]), unit(S(Y[target][TE]))
    W = M.coef(A[TR], cfg["alpha"])
    my = M.my
    f = lambda z: M.basis(z) @ W + my
    return dict(x=x, X=X, M=M, C=C, A=A, f=f, score=unit(f(X[TE])) @ C.T)


L = {}
for n in ("semantic", "motion", "human", "frame", "mpnet"):
    m = linear(e, frozen["best"][f"eeg/{n}"], n)
    keep(f"ridge | {n}", m["score"])
    if n in ("semantic", "motion"):
        L[n] = {k: m[k] for k in ("C", "score")}
        i = test_ids(e.row)
        by_reps(f"ridge | {n}", m["f"](m["x"][i]), e.row[i], m["C"])
z = lambda s: (s - s.mean()) / s.std()
keep("ridge | semantic + motion", z(L["semantic"]["score"]) + z(L["motion"]["score"]))

section("controls of the ridge")
cfg = frozen["best"]["eeg/semantic"]
m = linear(e, cfg, "semantic")
rng, null = np.random.default_rng(2), []
for _ in range(20 if FAST else 1000):
    A = m["A"][rng.permutation(N_TRAIN)]
    p = m["M"].basis(m["X"][TE]) @ m["M"].coef(A, cfg["alpha"]) + m["M"].my
    null.append(pct(np.diag(ranks(unit(p) @ m["C"].T)), N_TEST).mean())
obs = res["ridge | semantic"]["pct"]
res["ridge | shuffled training pairs"] = dict(mean=float(np.mean(null)), sd=float(np.std(null)), q=[float(v) for v in np.percentile(null, [2.5, 97.5])], p=float((1 + (np.array(null) >= obs).sum()) / 1001))
print("shuffled training pairs", res["ridge | shuffled training pairs"])
keep("ridge | before the onset", linear(e, cfg, "semantic", (-10, 0))["score"])
keep("ridge | 1.0-3.5 s", linear(e, cfg, "semantic", (100, 348))["score"])
for k, ch in groups.items():
    keep(f"ridge | {k}", linear(e, cfg, "semantic", channels=ch)["score"])
for n in ("semantic", "motion"):
    keep(f"eyes | {n}", linear(eye, frozen["best"][f"eye/{n}"], n)["score"])
# EEG without what the eye signals predict linearly (50 components, coefficients from the training videos)
E = video_mean(eye.trials(0, 348, 4), eye.row)
u, s, vt = np.linalg.svd(E[TR] - E[TR].mean(0), full_matrices=False)
G = np.c_[np.ones(N_TRAIN + N_TEST), (E - E[TR].mean(0)) @ vt[:50].T]
Xr = m["X"] - G @ np.linalg.lstsq(G[TR], m["X"][TR], rcond=None)[0]
M = Ridge(Xr[TR])
W = M.coef(m["A"][TR], cfg["alpha"])
keep("ridge | eye signals removed", unit(M.basis(Xr[TE]) @ W + M.my) @ m["C"].T)
res["paired | ridge - eyes"] = paired(res["ridge | semantic"]["ranks"], res["eyes | semantic"]["ranks"])
res["paired | occipital - frontal"] = paired(res["ridge | occipital"]["ranks"], res["ridge | frontal"]["ranks"])

section("silent training videos: trained on the 968 videos with sound, 32 candidates")
sil = np.array(SILENT) - 1


def held_out(ids):
    tr = np.setdiff1d(TR, ids)
    M, S = Ridge(m["X"][tr]), Space(Y["semantic"][tr], cfg["dim"], cfg["power"])
    W = M.coef(S(Y["semantic"][tr]), cfg["alpha"])
    return unit(M.basis(m["X"][ids]) @ W + M.my) @ unit(S(Y["semantic"][ids])).T


R = ranks(held_out(sil))
o = label_test(R)
o["ci"] = boot(pct(np.diag(R), 32))
aud, rng = np.setdiff1d(TR, sil), np.random.default_rng(3)
ref = [pct(np.diag(ranks(held_out(rng.choice(aud, 32, replace=False)))), 32).mean() for _ in range(100)]
o["with_sound_mean"], o["with_sound_sd"] = float(np.mean(ref)), float(np.std(ref))
res["ridge | silent videos"] = o
print(o)

section("time course: ridge on windows of 250 ms")
res["time course"] = {}
for a in range(-10, 331, 10):
    b = a + 10 if a < 0 else min(a + 25, 350)
    o = report(linear(e, {**cfg, "step": 5}, "semantic", (a, b))["score"])
    q = report(linear(e, {**frozen["best"]["eeg/motion"], "step": 5}, "motion", (a, b))["score"])
    res["time course"][a * 10] = dict(stop_ms=b * 10, semantic=o["pct"], ci=o["ci"], motion=q["pct"], ci_motion=q["ci"])
print({k: (round(v["semantic"], 3), round(v["motion"], 3)) for k, v in res["time course"].items()}, flush=True)
del m
e.cache = {}

# ---------------------------------------------------------------- 3. encoder
section("encoder, CineBrain configuration")


def encoder(name, options, X, keep_it=True, trials=None, seeds=SEEDS, perm=None, reps=True, vids=TR):
    """trials: optional subset of training trials. perm: broken pairs, video v gets the target of perm[v]."""
    c, avg, _ = split(options)
    S = Space(Y["semantic"][vids], c["dim"], c["power"])
    A, C = S(Y["semantic"]), unit(S(Y["semantic"][TE]))
    if perm is not None:
        A = np.concatenate([A[perm], A[TE]])
    it, iv = np.flatnonzero(e.row < N_TRAIN) if trials is None else trials, test_ids(e.row)
    P = [net.predict(net.fit(X[it], e.row[it], A, c, s, avg, options.get("head", "mean")), X[iv]) for s in seeds]
    ens = np.mean(P, 0)
    score = lambda p: unit(average(p, e.row[iv], N_TRAIN + N_TEST)[0][TE]) @ C.T
    if not keep_it:
        return score(ens), ens, C
    keep(name, score(ens))
    v = [report(score(p))["pct"] for p in P]
    res[name]["single_seeds"] = v
    print("  single seeds", np.round(v, 3))
    if reps:
        by_reps(name, ens, e.row[iv], C)
    return score(ens), ens, C


X = inputs("clean", e)
encoder("encoder | frozen", {}, X)
res["paired | encoder - ridge"] = paired(res["encoder | frozen"]["ranks"], res["ridge | semantic"]["ranks"])
res["paired | encoder - ridge, 1 repetition"] = paired(res["encoder | frozen | 1 repetitions"]["ranks"], res["ridge | semantic | 1 repetitions"]["ranks"])
rng, null = np.random.default_rng(4), []
for _ in range(2 if FAST else 20):
    null.append(pct(np.diag(ranks(encoder("", {}, X, False, perm=rng.permutation(N_TRAIN))[0])), N_TEST).mean())
res["encoder | shuffled training pairs"] = dict(mean=float(np.mean(null)), sd=float(np.std(null, ddof=1)), values=[float(v) for v in null])
print("shuffled training pairs", res["encoder | shuffled training pairs"], flush=True)

section("bridge with CineBrain: 2000 single trials for training, one trial in the test")
two = pick_reps(e.row, TR, 2, np.random.default_rng(5))
encoder("bridge | encoder, 1000 videos x 2", {}, X, trials=two)
Xn = X.clone()
Xn[:, :, :100] = 0
encoder("bridge | same, first second hidden", {}, Xn, trials=two)
encoder("encoder | first second hidden", {}, Xn)
del Xn

section("bridge, linear models on the same 2000 single trials")


def single_trial_ridge(name, x, dim, power, alphas):
    """Every trial is one example, as on CineBrain; alpha by five folds over the training videos if more than one is given."""
    S, C = Space(Y["semantic"][TR], dim, power), None
    A, C, v, scores_cv = S(Y["semantic"]), unit(S(Y["semantic"][TE])), e.row[two], np.zeros(len(alphas))
    f5 = np.random.default_rng(8).permutation(np.arange(N_TRAIN) % 5)
    for f in range(5) if len(alphas) > 1 else []:
        a, b = two[f5[v] != f], two[f5[v] == f]
        M, vids = Ridge(x[a].astype(np.float64)), np.flatnonzero(f5 == f)
        B, pos = M.basis(x[b]), np.searchsorted(vids, e.row[b])
        for j, al in enumerate(alphas):
            R = ranks(unit(B @ M.coef(A[e.row[a]], al) + M.my) @ unit(A[vids]).T)
            scores_cv[j] += pct(R[np.arange(len(b)), pos], len(vids)).mean() / 5
    al = alphas[int(scores_cv.argmax())]
    M, i = Ridge(x[two].astype(np.float64)), test_ids(e.row)
    P = M.basis(x[i]) @ M.coef(A[v], al) + M.my
    keep(name, unit(average(P, e.row[i], N_TRAIN + N_TEST)[0][TE]) @ C.T)
    res[name].update(alpha=al, cv=scores_cv.tolist())
    print("  alpha", al, "cross-validation, one trial", np.round(scores_cv, 3))
    by_reps(name, P, e.row[i], C)


AL = [0.1, 1, 10, 100, 1000]
single_trial_ridge("bridge | ridge, 1000 videos x 2", e.trials(cfg["whiten"], *WINDOWS[cfg["window"]], cfg["step"]), cfg["dim"], cfg["power"], AL)
single_trial_ridge("bridge | ridge, 0-3.5 s", e.trials(cfg["whiten"], 0, 348, cfg["step"]), cfg["dim"], cfg["power"], AL)
single_trial_ridge("bridge | ridge, 1.0-3.5 s", e.trials(cfg["whiten"], 100, 348, cfg["step"]), cfg["dim"], cfg["power"], AL)
# settings of the ridge tested on CineBrain: waves at 10 Hz and log power in five bands, no channel whitening, 128 dimensions, alpha 100
from scipy.signal import butter, sosfiltfilt  # noqa: E402

xc = net.clean(e.eeg, e.t, whiten=0.0).cpu().numpy()
wave, power = xc.reshape(len(xc), xc.shape[1], 35, 10).mean(-1).reshape(len(xc), -1), []
for lo, hi in ((1, 4), (4, 8), (8, 13), (13, 30), (30, 40)):
    power.append(np.log((sosfiltfilt(butter(4, [lo, hi], "band", fs=100, output="sos"), xc, axis=-1) ** 2).mean(-1) + 1e-6))
power = np.concatenate(power, -1)
for s in range(1, 9):
    i = np.flatnonzero(ses == s)
    power[i] -= power[i][e.row[i] < N_TRAIN].mean(0)
xc = np.concatenate([wave / np.sqrt(wave.shape[1]), power / np.sqrt(power.shape[1])], 1)
single_trial_ridge("bridge | ridge as on CineBrain", xc, 128, 0.0, [100])
del xc, wave, power

for label, key in (("tuned", "encoder_tuned"), ("repaired", "encoder_repaired")):
    section(f"{label} encoder: {frozen[key]}")
    o = frozen[key + "_options"]
    del X
    e.cache = {}
    X = inputs(o.get("input", "clean"), e)
    encoder(f"encoder | {label}", o, X)
    encoder(f"bridge | {label} encoder, 1000 videos x 2", o, X, trials=two)
    for other, ref in (("ridge", "ridge | semantic"), ("frozen encoder", "encoder | frozen")):
        res[f"paired | {label} encoder - {other}"] = paired(res[f"encoder | {label}"]["ranks"], res[ref]["ranks"])
rng, null = np.random.default_rng(9), []
for _ in range(1 if FAST else 10):
    null.append(pct(np.diag(ranks(encoder("", o, X, False, perm=rng.permutation(N_TRAIN))[0])), N_TEST).mean())
res["encoder | repaired, shuffled training pairs"] = dict(mean=float(np.mean(null)), sd=float(np.std(null)), values=[float(v) for v in null])
print("shuffled training pairs", res["encoder | repaired, shuffled training pairs"], flush=True)

section("learning curves")
res["curve"] = []
VIDS, KS = [250, 500, 1000], [1, 2, 3, 4, 6]
xr = e.trials(cfg["whiten"], *WINDOWS[cfg["window"]], cfg["step"])
iv = test_ids(e.row)
Xte = average(xr, e.row, N_TRAIN + N_TEST, iv)[0][TE]
rng1 = np.random.default_rng(6)
for nv in VIDS:
    for k in KS:
        for d in range(2 if FAST else 20 if (nv, k) != (1000, 6) else 1):
            rs = np.random.default_rng([7, nv, k, d])
            vids = np.sort(rs.choice(N_TRAIN, nv, replace=False))
            pick = pick_reps(e.row, vids, k, rs)
            Xa = average(xr, e.row, N_TRAIN, pick)[0]
            alphas, f5, inner = [0.01, 0.1, 1, 10, 100], rs.permutation(np.arange(nv) % 5), np.zeros(5)
            for f in range(5):
                a, b = vids[f5 != f], vids[f5 == f]
                M, S = Ridge(Xa[a]), Space(Y["semantic"][a], cfg["dim"], cfg["power"])
                B, T, C = M.basis(Xa[b]), S(Y["semantic"][a]), unit(S(Y["semantic"][b]))
                for j, al in enumerate(alphas):
                    W = M.coef(T, al)
                    inner[j] += pct(np.diag(ranks(unit(B @ W + M.my) @ C.T)), len(b)).mean()
            al = alphas[int(inner.argmax())]
            M, S = Ridge(Xa[vids]), Space(Y["semantic"][vids], cfg["dim"], cfg["power"])
            W, C = M.coef(S(Y["semantic"][vids]), al), unit(S(Y["semantic"][TE]))
            r24 = np.diag(ranks(unit(M.basis(Xte) @ W + M.my) @ C.T))
            one = np.stack([rs.choice(np.flatnonzero(e.row == v), 20) for v in TE], 1)
            P1 = M.basis(xr[one.ravel()]) @ W + M.my
            r1 = np.mean([np.diag(ranks(unit(P1[q * N_TEST:(q + 1) * N_TEST]) @ C.T)) for q in range(20)], 0)
            res["curve"].append(dict(model="ridge", videos=nv, reps=k, draw=d, trials=len(pick), alpha=al, all_reps=r24.tolist(), one_rep=r1.tolist()))
            if d < (1 if FAST else 5):  # repaired encoder: same draws, one seed each
                sc, ens, C = encoder("", o, X, False, trials=pick, seeds=[d], vids=vids)
                one = [rs.choice(np.flatnonzero(e.row[iv] == v), 20) for v in TE]
                r1 = np.mean([np.diag(ranks(unit(np.stack([ens[o[q]] for o in one])) @ C.T)) for q in range(20)], 0)
                res["curve"].append(dict(model="encoder", videos=nv, reps=k, draw=d, trials=len(pick), all_reps=np.diag(ranks(sc)).tolist(), one_rep=r1.tolist()))
        for mod in ("ridge", "encoder"):
            q = [r for r in res["curve"] if (r["model"], r["videos"], r["reps"]) == (mod, nv, k)]
            v = {w: pct(np.mean([r[w] for r in q], 0), N_TEST) for w in ("all_reps", "one_rep")}
            print(f"{mod:8s} {nv:4d} videos x {k} (~{np.mean([r['trials'] for r in q]):.0f} trials): " + "  ".join(f"{w} {a.mean():.3f} [{boot(a)[0]:.3f}, {boot(a)[1]:.3f}]" for w, a in v.items()), flush=True)
    save()


def cell(mod, nv, k, w):
    return np.mean([r[w] for r in res["curve"] if (r["model"], r["videos"], r["reps"]) == (mod, nv, k)], 0)


res["curve contrasts"] = {}
for mod in ("ridge", "encoder"):
    for w in ("all_reps", "one_rep"):
        for (a, b) in (((1000, 1), (250, 4)), ((1000, 1), (500, 2)), ((1000, 3), (500, 6)), ((1000, 6), (1000, 1)), ((1000, 6), (250, 6))):
            q = paired(cell(mod, *a, w), cell(mod, *b, w))
            res["curve contrasts"][f"{mod} {w} {a[0]}x{a[1]} - {b[0]}x{b[1]}"] = q
            print(f"{mod} {w} {a[0]}x{a[1]} - {b[0]}x{b[1]}: {q['diff']:+.3f} [{q['ci'][0]:+.3f}, {q['ci'][1]:+.3f}] p {q['p']:.4f}")

for k, v in res.items():
    if k.startswith("paired"):
        print(k, v)
res["frozen_sha256"] = hashlib.sha256(text.encode()).hexdigest()
np.savez_compressed(out / "scores.npz", **saved)
json.dump(res, open(out / "results.json", "w"), indent=1)
print(f"done in {time.time() - t0:.0f} s")
