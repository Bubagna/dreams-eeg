"""Separate recomputation, numpy in double precision on the CPU. Shares with the main code only the random draws of the calibration trials (`order_of_trials`) and the chosen settings.

part 1: models (c) and (d) from the raw arrays, dual ridge instead of primal, explicit loops; compared video by video with the saved ranks.
part 2: headline numbers from the saved ranks (means, t test, bootstrap, Holm, minutes) written again without summarise.py.
Usage: verify.py RUN_DIR models | numbers
"""
import csv
import json
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np  # noqa: E402
from scipy import stats as st  # noqa: E402

RUN = Path(sys.argv[1])


def models():
    from cross import NAMES, POST, ROOT, order_of_trials
    fold = np.load(RUN / "linear/true.npz")["fold"]
    saved, sizes = np.load(RUN / "linear/true.npz")["ranks"], np.load(RUN / "linear/true.npz")["sizes"].tolist()
    settings, text = json.load(open(RUN / "dev_linear.json")), np.load(ROOT / "targets/semantic.npy")[:1000].astype(float)
    data = {}
    for s in range(1, 7):
        rows = [(int(r["session"]), int(r["video"])) for r in csv.DictReader(open(ROOT / f"sub-{s:02}/trials.csv"))]
        eeg = np.load(ROOT / f"sub-{s:02}/eeg.npy", mmap_mode="r")
        keep = [i for i, r in enumerate(rows) if r[1] <= 1000]
        x = np.stack([np.nan_to_num(np.asarray(eeg[i, :, 10:110], float)).reshape(127, 20, 5).mean(2) for i in keep]) * 1e6
        data[s] = x, np.array([rows[i][0] for i in keep]), np.array([rows[i][1] - 1 for i in keep])

    def shrunk(values, session, fn, pool):
        n = len(values)
        return {k: (n and ((session == k).sum() * fn(values[session == k]) if (session == k).any() else 0) + 50 * pool) / ((session == k).sum() + 50) for k in range(1, 9)}

    def zscore(x, session, cal):
        m = shrunk(x[cal], session[cal], lambda v: v.mean(0), x[cal].mean(0))
        v = {k: ((((x[cal][session[cal] == k] - m[k]) ** 2).sum(0) if (session[cal] == k).any() else 0) + 50 * x[cal].var(0)) / ((session[cal] == k).sum() + 50) for k in m}
        return np.stack([np.clip((a - m[k]) / np.sqrt(v[k]), -5, 5) for a, k in zip(x, session)]), x[cal].mean(0), x[cal].var(0)

    def root(C):
        C = 0.9 * C + 0.1 * np.trace(C) / len(C) * np.eye(len(C))
        w, v = np.linalg.eigh(C)
        return v @ np.diag(1 / np.sqrt(w)) @ v.T

    def clean(x, session, cal):
        z, m0, v0 = zscore(x, session, cal)
        cov = lambda v: np.tensordot(v, v, ([0, 2], [0, 2])) / (len(v) * v.shape[2])
        C0 = cov(z[cal])
        C = shrunk(z[cal], session[cal], cov, C0)
        W = {k: root(c) for k, c in C.items()}
        y, _, _ = zscore(np.stack([W[k] @ a for a, k in zip(z, session)]), session, cal)
        return y, root(C0) @ (m0 / np.sqrt(v0))

    def turn(ref, e):
        u, _, v = np.linalg.svd(ref @ e.T / np.linalg.norm(ref) / np.linalg.norm(e) + 0.01 * np.eye(127))
        return u @ v

    worst, rows = 0, []
    for P, f in ((1, 0), (2, 3), (3, 1), (4, 4), (5, 2), (6, 0)):
        tr, va = np.where(fold != f)[0], np.where(fold == f)[0]
        mu = text[tr].mean(0)
        axes = np.linalg.svd(text[tr] - mu, full_matrices=False)[2][:128]
        Z = (text - mu) @ axes.T
        others = {}
        for s in data:
            if s != P:
                x, ses, vid = data[s]
                y, e = clean(x, ses, np.where(np.isin(vid, tr))[0])
                others[s] = np.stack([y[vid == v].mean(0) for v in tr]), e
        ref = sum(e / np.linalg.norm(e) for _, e in others.values()) / 5
        x, ses, vid = data[P]

        class Me:
            sub, t = P, np.c_[ses, ses, ses, vid + 1]
        order = order_of_trials(Me, tr, 0)
        for n in (104, 626):
            cal = order[:n]
            assert len(set(vid[cal])) == n and not set(vid[cal]) & set(va) and not set(tr) & set(va)
            y, e = clean(x, ses, cal)
            seen = np.unique(vid[cal])
            own, test = np.stack([y[cal][vid[cal] == v].mean(0) for v in seen]), np.stack([y[vid == v].mean(0) for v in va])
            for j, m in enumerate("cd"):
                c, alpha, _ = settings[f"{P} {f}"]["best"][f"{m} {n}"]
                al, emph, w = eval(c)
                g = np.array([(1 / 35 if q in POST else 0) + 0.1 / 127 if emph else 1 / 127 for q in NAMES]) ** 0.5
                shape = lambda a, R: (np.einsum("cd,vdt->vct", R, a) * g[:, None]).reshape(len(a), -1)
                R = turn(ref, e) if al == "erp" else np.eye(127)
                A, B, T = [shape(own, R)], [Z[seen] - Z[seen].mean(0)], shape(test, R) - shape(own, R).mean(0)
                A[0] = A[0] - A[0].mean(0)
                k = np.ones(len(seen))
                if m == "d":
                    for xo, eo in others.values():
                        a = shape(xo, turn(ref, eo) if al == "erp" else np.eye(127))
                        A.append(a - a.mean(0)), B.append(Z[tr] - Z[tr].mean(0))
                        k = np.r_[k, np.full(len(tr), w)]
                A, B = np.concatenate(A) * np.sqrt(k)[:, None], np.concatenate(B) * np.sqrt(k)[:, None]
                K = A @ A.T
                pred = T @ A.T @ np.linalg.solve(K + alpha * np.trace(K) / k.sum() * np.eye(len(K)), B)
                S = np.array([[p @ q / np.linalg.norm(p) / np.linalg.norm(q) for q in Z[va]] for p in pred])
                r = np.array([(st.rankdata(S[i])[i] - 1) / 199 for i in range(200)])
                d = np.abs(r - saved[j, P - 1, sizes.index(n), 0, 0, va])
                worst = max(worst, d.max())
                rows.append((P, f, n, m, round(r.mean(), 4), round(float(saved[j, P - 1, sizes.index(n), 0, 0, va].mean()), 4), int((d > 0.0026).sum()), round(float(d.max()), 4)))
                print("person, fold, trials, model, here, saved, videos that differ by more than half a rank, largest difference:", rows[-1], flush=True)
    assert all(abs(r[4] - r[5]) < 5e-4 for r in rows)
    print("part 1 agrees; largest single difference", worst)


def numbers():
    ref, res = json.load(open(RUN / "summary.json")), {}
    z = np.load(RUN / "linear/true.npz")["ranks"][:, :, :, :, 0].astype(float)
    table = {m: np.nanmean(z[i], 2) for i, m in enumerate("cd")}
    n = np.zeros((2, 6, 7, 2, 1000)) * np.nan
    for P in range(1, 7):
        for f in range(5):
            q = np.load(RUN / f"nets/true_{P}_{f}.npz")
            n[:, P - 1][:, :, :, q["videos"]] = q["ranks"][:, :, :, 3, 0]
    import warnings
    warnings.simplefilter("ignore")
    table |= {m: np.nanmean(n[i], 2) for i, m in enumerate("ab")}
    size = {"10": 1, "30": 2, "60": 3, "120": 4}
    rng, ps = np.random.default_rng(99), {}
    for x, y in (("b", "a"), ("d", "c")):
        for k, i in size.items():
            d = table[x][:, i] - table[y][:, i]
            t = st.ttest_1samp(d.mean(1), 0)
            boot = np.array([d[:, rng.integers(0, 1000, 1000)].mean() for _ in range(4000)])
            ps[f"{x}-{y} {k}"] = max(t.pvalue, 2 * st.norm.sf(abs(d.mean()) / boot.std())), d.mean(), t.confidence_interval()
    left, last = sorted(ps, key=lambda k: ps[k][0]), 0
    for i, k in enumerate(left):
        last = max(last, min(1, (8 - i) * ps[k][0]))
        r = ref["contrasts averaged"][k]
        print(k, "difference", round(ps[k][1], 4), "Holm p", round(last, 4), "| saved", round(r["value"], 4), round(r["holm"], 4), r["verdict"])
        assert abs(ps[k][1] - r["value"]) < 1e-6 and (last < 0.05) == (r["holm"] < 0.05) and abs(last - r["holm"]) < 0.01
    g = {m: np.r_[0.5, v.mean((0, 2))[1:]] for m, v in table.items()}
    x = np.log([1, 10, 30, 60, 120, 240, ref["minutes_all"]])
    base = np.maximum.accumulate(np.maximum(g["a"], g["c"]))
    fine = np.linspace(x[0], x[-1], 400001)
    curve = np.interp(fine, x, base)
    for m in "bd":
        for k, i in size.items():
            y = np.exp(fine[np.argmax(curve >= g[m][i])]) if curve[-1] > g[m][i] else np.inf
            s = ref["minutes"][f"{m} {k} | ac"]["minutes"]
            print(m, k, "minutes", round(float(y), 1), "saved", round(s, 1))
            assert (np.isinf(y) and np.isinf(s)) or abs(y - s) < 0.02 * s
    print("part 2 agrees")


globals()[sys.argv[2]]()
