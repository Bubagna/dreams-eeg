"""Exploratory follow-up on Season 7. Plan and rule in the log of notes/cinebrain_new_files_protocol_2026-12-30.md."""
import csv
import json

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.signal import butter, resample_poly, sosfiltfilt

from paths import DATA, EPISODES, OLD, RUNS

FS, T, ALPHA, ND = 25, 27000, 0.1, 10000
S7, S9 = list(range(10)), list(range(10, 18))
CAND = [v for v in range(30) if v not in (18, 19)]
rng = np.random.default_rng(7)
bp = butter(2, [0.3, 8], "band", fs=50, output="sos")
z = lambda x: (x - x.mean(-1, keepdims=True)) / (x.std(-1, keepdims=True) + 1e-9)


def finish(x):
    x = sosfiltfilt(bp, x, axis=1)
    x -= np.median(x, 0)
    tr = x.reshape(64, -1, 40)
    x = (tr - np.median(tr, 1, keepdims=True)).reshape(64, -1)
    x /= 1.4826 * np.median(np.abs(x), 1, keepdims=True) + 1e-9
    return z(resample_poly(np.clip(x, -4, 4), 1, 2, axis=1))


def new_eeg(e):
    x = np.load(DATA / f"processed/EEG/sub-0001/run-{e + 1:02d}.npy").transpose(1, 0, 2).reshape(64, -1).astype(np.float64) * 1e6
    return finish(resample_poly(x - np.median(x, 1, keepdims=True), 1, 20, axis=1))


def raw_eeg(e):
    x = np.load(OLD / f"raw50/sub01_{EPISODES[e][1:3]}{EPISODES[e][4:6]}.npy").astype(float)
    k = round(50 * float(list(csv.DictReader(open(DATA / f"rawdata/behavior/sub-0001/run-{e + 1:02d}.csv", encoding="utf-8-sig")))[0]["videoStartTime"]))
    x = x[:, k:]
    return finish(np.pad(x, ((0, 0), (0, 54000 - x.shape[1]))))


ENV = np.load(RUNS / "audio_env_new_50hz.npy").astype(np.float64)
stim = {"mean": ENV[:, 6], "front": ENV[:, :2].mean(1), "centre": ENV[:, 2]}
stim = {k: z(resample_poly(sosfiltfilt(bp, v.reshape(30, -1), axis=1), 1, 2, axis=1)) for k, v in stim.items()}
WINDOWS = {"0 to 0.5": np.arange(0, 13), "-0.4 to 0.6": np.arange(-10, 16), "-0.4 to 1.0": np.arange(-10, 26), "0.2 to 1.0": np.arange(5, 26)}
NOM, K15 = np.arange(-12, 13), np.arange(-15 * FS, 15 * FS + 1)
NC = np.arange(20 * FS, T - 20 * FS)


class Season:
    def __init__(self, X, lags, Y):
        self.X, self.lags, self.Y, self.FY = X, lags, Y, np.conj(np.fft.rfft(Y))
        self.C, self.xc = {}, {}
        for e, x in X.items():
            L = self.rows(x)
            self.C[e] = L @ L.T / T
            self.xc[e] = np.fft.irfft(np.fft.rfft(x) * self.FY[e], n=T) / T

    def rows(self, x):
        return np.concatenate([np.roll(x, -l, axis=1) for l in self.lags])

    def b(self, e, s=0):
        return self.xc[e][:, (s + self.lags) % T].T.ravel()

    def factor(self, group):
        A = np.mean([self.C[e] for e in group], 0)
        return cho_factor(A + ALPHA * np.trace(A) / len(A) * np.eye(len(A)))

    def fit(self, group):
        return cho_solve(self.factor(group), np.mean([self.b(e) for e in group], 0))

    def curves(self, e, w):
        c = np.fft.irfft(np.fft.rfft(z(w @ self.rows(self.X[e]))) * self.FY[CAND], n=T) / T
        return c / c.std()


def pooled_test(C, eps, win):
    own = [CAND.index(e) for e in eps]
    q = np.sum([c[o, win % T] for c, o in zip(C, own)], 0) / np.sqrt(len(eps))
    nd = ND if len(win) < 100 else 3000
    m = np.empty(nd)
    for a in range(0, nd, 500):
        tot = 0
        for c, o in zip(C, own):
            v = rng.integers(0, len(CAND) - 1, 500)
            v += v >= o
            tot = tot + c[v[:, None], (rng.choice(NC, 500)[:, None] + win) % T]
        m[a:a + 500] = (tot / np.sqrt(len(eps))).max(1)
    return {"z": float(q.max()), "lag_s": float(win[q.argmax()] / FS), "p": float((1 + (m >= q.max()).sum()) / (1 + nd)), "null95": float(np.percentile(m, 95))}


def singles(C, eps):
    out = []
    for c, e in zip(C, eps):
        o = CAND.index(e)
        w = np.delete(c, o, 0)
        r = {"episode": EPISODES[e]}
        for name, win, step in (("nominal", NOM, 2 * FS), ("15s", K15, 31 * FS)):
            nul = np.concatenate([w[:, (win + s) % T].max(1) for s in range(0, T, step)])
            q = c[o, win % T]
            r[name] = [round(float(q.max()), 2), float(win[q.argmax()] / FS), round(float((1 + (nul >= q.max()).sum()) / (1 + len(nul))), 4)]
        r["rank"] = int((c[:, NOM].max(1) > c[o, NOM].max()).sum()) + 1
        out.append(r)
    return out


def blocks(S, e, w):
    """Six blocks of 180 s: best z within +-5 s in each, own audio against every wrong audio at many offsets."""
    p, L, k = z(w @ S.rows(S.X[e])), 180 * FS, np.arange(-5 * FS, 5 * FS + 1)
    o, tot, best = CAND.index(e), 0, []
    F = [np.conj(np.fft.rfft(z(S.Y[CAND][:, i * L:(i + 1) * L]))) for i in range(6)]
    for i in range(6):
        fp = np.fft.rfft(z(p[i * L:(i + 1) * L]))
        c = np.fft.irfft(fp * F[i], n=L) / L
        c /= c.std()
        q = c[o, k % L]
        best.append((round(float(q.max()), 1), float(k[q.argmax()] / FS)))
        # null: block maxima of the wrong audios at offsets far from zero as well, combined at random over blocks
        n = np.concatenate([np.delete(c, o, 0)[:, (k + s) % L].max(1) for s in range(0, L, 11 * FS)])
        tot = tot + rng.choice(n, 5000)
    s = sum(b[0] for b in best)
    return {"episode": EPISODES[e], "blocks": best, "sum": round(s, 1), "p": round(float((1 + (tot >= s).sum()) / 5001), 4)}


res = {}
for source, loader in (("new files", new_eeg), ("raw EEG", raw_eeg)):
    X = {e: loader(e) for e in S7 + S9}
    r = res[source] = {"windows": {}}
    best = None
    for name, lags in WINDOWS.items():
        S = Season({e: X[e] for e in S9}, lags, stim["mean"])
        C = [S.curves(e, S.fit([f for f in S9 if f != e])) for e in S9]
        t = pooled_test(C, S9, NOM)
        r["windows"][name] = t
        print(source, "| Season 9, decoder window", name, t, flush=True)
        if best is None or t["z"] > best[0]:
            best = (t["z"], name)
    lags = WINDOWS[best[1]]
    print(source, "chosen window:", best[1])
    r["chosen"] = best[1]
    for ch in ("mean", "front", "centre"):
        S = Season(X, lags, stim[ch])
        w9 = S.fit(S9)
        C9 = [S.curves(e, S.fit([f for f in S9 if f != e])) for e in S9]
        C7 = [S.curves(e, w9) for e in S7]
        C7B = [S.curves(e, S.fit([f for f in S7 if f != e])) for e in S7]
        for name, C, eps in (("Season 9, A", C9, S9), ("Season 7, A", C7, S7), ("Season 7, B", C7B, S7)):
            d = r[f"{ch} | {name}"] = {"nominal": pooled_test(C, eps, NOM), "15s": pooled_test(C, eps, K15), "episodes": singles(C, eps)}
            print(f"\n{source} | {ch} | {name}: nominal {d['nominal']} | 15 s {d['15s']}")
            for q in d["episodes"]:
                print("   ", q["episode"], "nominal z, lag, p", q["nominal"], "rank", q["rank"], "| 15 s", q["15s"])
        if ch == "mean":
            r["blocks"] = [blocks(S, e, w9 if e in S7 else S.fit([f for f in S9 if f != e])) for e in S7 + S9]
            print("\nblocks of 180 s")
            for q in r["blocks"]:
                print("   ", q)
            # decoder fitted on Season 7, tested on Season 9; null with shifted Season 7 pairs
            f7 = S.factor(S7)
            P = {e: S.rows(S.X[e]) for e in S9}

            def transfer(shift):
                w = cho_solve(f7, np.mean([S.b(e, s) for e, s in zip(S7, shift)], 0))
                q = 0
                for e in S9:
                    c = np.fft.irfft(np.fft.rfft(z(w @ P[e])) * S.FY[e], n=T) / T
                    q = q + c[NOM] / c.std()
                return float((q / np.sqrt(len(S9))).max())

            true = transfer([0] * 10)
            nul = np.array([transfer(rng.choice(NC, 10)) for _ in range(300)])
            r["transfer 7 to 9"] = {"z": true, "p": float((1 + (nul >= true).sum()) / 301), "null95": float(np.percentile(nul, 95)), "null_median": float(np.median(nul))}
            print("decoder fitted on Season 7, tested on Season 9:", r["transfer 7 to 9"], flush=True)
json.dump(res, open(RUNS / "explore.json", "w"), indent=1)
