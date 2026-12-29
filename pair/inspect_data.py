"""Structure of the PAIR arrays, without labels and without any content decoding. Usage: inspect_data.py DATA_DIR OUT_JSON"""
import hashlib
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

D = Path(sys.argv[1])
NAMES = [f"sub-{s:03}_recording-{r:02}.npy" for s in range(1, 21) for r in range(1, 4)]


def one(n):
    o, summ = dict(file=n), []
    amp, lev = {}, {}
    for c, T in (("watch", 400), ("recall", 600)):
        x = np.load(D / f"{c}_cleaned" / n, allow_pickle=False)
        assert x.shape == (5, 50, 62, T)
        x = x.reshape(250, 62, T)
        sd, m = x.std(-1), x.mean(-1)
        ch = np.median(sd, 0)
        o[c] = dict(dtype=str(x.dtype), finite=bool(np.isfinite(x).all()), median_sd=float(np.median(sd)), channel_sd_min=float(ch.min()), channel_sd_max=float(ch.max()),
                    flat_channel_trials=int((sd < 1e-9).sum()), max_abs=float(np.abs(x).max()), epoch_mean_sd_ratio=float(np.median(m.std(0) / ch)),
                    trial_sd_cv=float(np.median(sd.std(0) / sd.mean(0))), avg_ref=float(np.abs(x.mean(1)).mean() / np.abs(x).mean()),
                    bad_trials=int((sd.max(1) > 10 * np.median(sd)).sum()))
        e = np.linalg.eigvalsh(np.cov(x[::5].transpose(1, 0, 2).reshape(62, -1)))[::-1]
        o[c]["rank_1e-6"] = int((e > e[0] * 1e-6).sum())
        f = np.abs(np.fft.rfft(x[::5] - x[::5].mean(-1, keepdims=True))) ** 2
        fr, p = np.fft.rfftfreq(T, 1 / 200), f.mean((0, 1))
        o[c]["power_share"] = {k: float(p[(fr >= a) & (fr < b)].sum() / p.sum()) for k, a, b in (("<1", 0.1, 1), ("1-4", 1, 4), ("4-8", 4, 8), ("8-13", 8, 13), ("13-30", 13, 30), ("30-100", 30, 101))}
        o[c]["line_50"] = float(p[np.argmin(abs(fr - 50))] / np.median(p[(fr > 40) & (fr < 60)]))
        o[c]["hash"] = [hashlib.md5(t.tobytes()).hexdigest() for t in x]
        summ.append(x[:, :, ::4].astype(np.float32))
        la = np.log(sd + 1e-12)
        amp[c], lev[c] = la - la.mean(0), m - m.mean(0)
        o[c]["first_last"] = [x[:, :, 0].tolist(), x[:, :, -1].tolist()]
    # do trial k of watch and trial k+lag of recall belong together? (amplitude after removing the slow trend, and level)
    def lag(a, b):
        z = lambda v: (v - v.mean(0)) / v.std(0)
        A, B, r = z(np.diff(a, 2, axis=0)), z(np.diff(b, 2, axis=0)), {}
        for l in range(-3, 4):
            i = np.arange(max(0, -l), min(248, 248 - l))
            r[l] = float((A[i] * B[i + l]).mean())
        return r
    o["amplitude_corr_by_lag"], o["level_corr_by_lag"] = lag(amp["watch"], amp["recall"]), lag(lev["watch"], lev["recall"])
    j = [np.asarray(o[c].pop("first_last")) for c in ("watch", "recall")]
    o["watch_end_vs_recall_start"] = {l: float(np.corrcoef(j[0][1][max(0, -l):250 - max(0, l)].ravel(), j[1][0][max(0, l):250 + min(0, l)].ravel())[0, 1]) for l in range(-2, 3)}
    # published features against a recomputation from the arrays (alpha power)
    q = np.load(D / "watch_PSD_DE" / n, allow_pickle=False)
    o["psd_shape"] = list(q.shape)
    x = np.load(D / "watch_cleaned" / n, allow_pickle=False).reshape(250, 62, 400)
    fr = np.fft.rfftfreq(400, 1 / 200)
    a = np.log((np.abs(np.fft.rfft(x * np.hanning(400))) ** 2)[..., (fr >= 8) & (fr < 14)].mean(-1))
    b = np.log(np.abs(q[0].reshape(250, 62, 5)[..., 2]) + 1e-12)
    o["psd_matches_array"] = float(np.corrcoef((a - a.mean(0)).ravel(), (b - b.mean(0)).ravel())[0, 1])
    o["avg_cov"] = np.cov(summ[0].transpose(1, 0, 2).reshape(62, -1)).ravel().tolist()
    return o


if __name__ == "__main__":
    with Pool(int(sys.argv[3]) if len(sys.argv) > 3 else 8) as p:
        R = p.map(one, NAMES, chunksize=1)
    h, dup = {}, []
    for o in R:
        for c in ("watch", "recall"):
            for k, v in enumerate(o[c].pop("hash")):
                if v in h:
                    dup.append([h[v], [o["file"], c, k]])
                h[v] = [o["file"], c, k]
    cov = np.array([o.pop("avg_cov") for o in R])
    C = np.corrcoef(cov)
    s = np.repeat(np.arange(20), 3)
    same = (s[:, None] == s) & ~np.eye(60, dtype=bool)
    out = dict(duplicate_trials=dup, covariance_similarity=dict(same_person=float(C[same].mean()), other=float(C[s[:, None] != s].mean()),
               nearest_is_same_person=int(sum(s[np.argmax(np.where(np.eye(60)[i], -9, C[i]))] == s[i] for i in range(60)))), files=R)
    json.dump(out, open(sys.argv[2], "w"), indent=1)
    print("duplicate trials", len(dup), out["covariance_similarity"])
    for c in ("watch", "recall"):
        for k in ("finite", "median_sd", "channel_sd_min", "channel_sd_max", "flat_channel_trials", "max_abs", "epoch_mean_sd_ratio", "trial_sd_cv", "avg_ref", "bad_trials", "rank_1e-6", "line_50"):
            v = np.array([float(o[c][k]) for o in R])
            print(c, k, np.array([v.min(), np.median(v), v.max()]).round(4), "extreme files", [R[i]["file"][4:16] for i in np.argsort(v)[[0, -1]]])
        print(c, {k: round(float(np.median([o[c]["power_share"][k] for o in R])), 3) for k in R[0][c]["power_share"]})
    for k in ("amplitude_corr_by_lag", "level_corr_by_lag", "watch_end_vs_recall_start"):
        print(k, {l: [round(float(q), 3) for q in np.percentile([o[k][l] for o in R], (0, 50, 100))] for l in R[0][k]})
        a = np.array([[o[k][l] for l in R[0][k]] for o in R])
        print("  files whose maximum is at lag", dict(zip(*np.unique(np.array(list(R[0][k]))[a.argmax(1)], return_counts=True))))
    print("psd vs array", np.percentile([o["psd_matches_array"] for o in R], (0, 50, 100)).round(3))
