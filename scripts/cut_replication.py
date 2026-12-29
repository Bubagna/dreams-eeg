"""Shot-cut tests of cut_response.py, cut_response2.py and cut_response4.py on other subjects, unchanged.

Usage: cut_replication.py clean|run RUN_DIR SUBJECT [SUBJECT ...]    (protocol: notes/replication_protocol_2026-12-22.md)
The functions are taken from the original scripts; only the list of subjects changes. Subjects 1 and 2 can be given as a check.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import raw_clean200 as rc
from common import SCRATCH

mode, run, subjects = sys.argv[1], Path(sys.argv[2]), tuple(sys.argv[3:])
rc.ROOT.update({s: rc.DATA / f"CineBrain_EEG_raw_{s}/extracted/{s}" for s in subjects if s not in rc.ROOT})
run.mkdir(parents=True, exist_ok=True)

if mode == "clean":
    with ProcessPoolExecutor(2) as pool:
        jobs = [(s, e) for s in subjects for e in range(1, 9)]
        assert not any((rc.OUT / f"{s}_{e}.npz").exists() for s, e in jobs)
        res = []
        for r in pool.map(rc.run, jobs):
            res.append(r)
            print(json.dumps(r), flush=True)
    json.dump(res, open(run / "quality.json", "w"), indent=1)
    sys.exit()

import cut_response as cr

cr.SUBJ = subjects
from scipy.signal import resample_poly, sosfiltfilt

res, rng = {}, np.random.default_rng(0)
quality = json.load(open(SCRATCH / "raw200/quality.json")) + (json.load(open(run / "quality.json")) if (run / "quality.json").exists() else [])
gain = {(r["subj"], r["ep"]): r["gain"] for r in quality}
print("start of the film", {s: [round(cr.start(s, e), 2) for e in cr.EP] for s in subjects})

print("== TEST 1: occipital response that repeats across episodes")
main = {}
for s in subjects:
    main[s] = []
    for e in cr.EP:
        y, good = cr.load(s, e)
        t0 = cr.start(s, e)
        main[s].append(cr.Episode(y, good, cr.impulses(cr.cuts[f"ep{e}"] + t0, y.shape[1]), cr.audio(e, t0, y.shape[1]), rng))
primary = cr.Test(main, cr.OCC)
res["test1"] = primary.report("occipital, 50-350 ms")

amps = np.array([0.25, 0.5, 0.75, 1, 1.25, 1.5, 2, 2.5, 3, 4, 5, 7, 10])
res["test1_sensitivity"] = {"amps": amps.tolist()}
for shape in ("P1-N1", "slow 200 ms"):
    for label, jit, off, draws in (("exact times", 0, 0, 1), ("frame jitter", 0.0625, 0, 1), ("frame jitter + 0.1 s start error", 0.0625, 0.1, 20)):
        d = []
        for _ in range(draws):
            tmpl = {}
            for s in subjects:
                rows = []
                for e, E in zip(cr.EP, main[s]):
                    c = cr.cuts[f"ep{e}"] + cr.start(s, e)
                    i = np.round((c + rng.uniform(-jit, jit, len(c)) + (rng.normal(0, off) if off else 0)) * 1000).astype(int)
                    x = np.zeros(E.n * 10)
                    np.add.at(x, i[(i > 0) & (i < len(x))], 1)
                    x = np.convolve(x, cr.waveform(shape, np.arange(-200, 800) / 1000))[200: 200 + len(x)]
                    y = np.zeros((64, E.n))
                    y[cr.OCC] = sosfiltfilt(cr.bp, resample_poly(x, 1, 10)) * gain[s, e]
                    y -= y[rc.SCALP].mean(0)
                    rows.append(primary.f(E.response(y, [0])[0] * E.good))
                tmpl[s] = np.stack(rows)
            d.append(primary.detection(tmpl, amps))
        d = np.mean(d, 0)
        amp80 = float(np.interp(0.8, d, amps)) if d.max() >= 0.8 else None
        res["test1_sensitivity"][f"{shape}, {label}"] = {"detected": d.tolist(), "amp80": amp80}
        print(f"{shape:12s} {label:34s} 80 % at {amp80} uV |", d.round(2).tolist(), flush=True)

print("== TEST 2: decoder of the cuts, sound removed, posterior half")
src = open(Path(__file__).with_name("cut_response4.py")).read().split('decode("cuts, sound left in')[0]
old = '"positive": int('
assert src.count(old) == 1
ns = {"__name__": "cut_response4"}
exec(src.replace(old, '"null_mean": float(q.mean()), "null_sd": float(q.std()), ' + old), ns)
decode, post = ns["decode"], ns["sets"]["posterior half (y < 0)"]
decode("cuts, sound removed, posterior half", ns["XR"], "cuts", post, subjects)
t2 = ns["res"]["cuts, sound removed, posterior half"]
print(f"   null sd of r {t2['null_sd']:.4f}: detected 80 % of the time from r {t2['null_mean'] + 2.485 * t2['null_sd']:.4f}")
decode("envelope, posterior half (positive control)", ns["X"], "envelope", post, subjects)
res["test2"] = dict(ns["res"])


def prepare(s, e, x):
    """Same steps as in cut_response4.py, from the 50 Hz EEG to the EEG without sound."""
    n, f = ns["n"], ns["f"]
    x = sosfiltfilt(ns["sos"], x, axis=1)
    x = ns["z"](np.clip(x / (1.4826 * np.median(np.abs(x), 1, keepdims=True)), -4, 4))
    v = ns["target"]("envelope", s, e, n)
    S = np.concatenate([np.stack([np.roll(f(u), k) for k in range(-25, 51, 2)]) for u in (v, np.maximum(np.gradient(v), 0))])
    return x - np.linalg.solve(S @ S.T + 1e-3 * n * np.eye(len(S)), S @ x.T).T @ S


s0 = subjects[0]
assert np.allclose(prepare(s0, 1, ns["RAW"][s0, 1]), ns["XR"][s0, 1])
json.dump(res, open(run / "results.json", "w"), indent=1)

print("== supporting: repeats between quarters of the cuts of the same episode")
src = open(Path(__file__).with_name("cut_response2.py")).read().split('res["A cuts scalp"]')[0]
argv, sys.argv = sys.argv, ["", str(run)]
n2 = {"__name__": "cut_response2"}
exec(src, n2)
sys.argv = argv
res["quarters"] = n2["res"]["A cuts occipital"]
json.dump(res, open(run / "results.json", "w"), indent=1)

if "sub01" in subjects:
    sys.exit()  # check of the code only
print("== sensitivity of test 2: artificial occipital response, frame jitter and 0.1 s start error, 6 draws each")
res["test2_sensitivity"] = {}
occ = np.isin(np.arange(60), cr.OCC)
for shape in ("P1-N1", "slow 200 ms"):
    for a in (1, 1.5, 2, 3):
        p = []
        for i in range(6):
            D = {}
            for s in subjects:
                for e in cr.EP:
                    x = np.roll(ns["RAW"][s, e], rng.integers(3000, 25000), axis=1)
                    c = cr.cuts[f"ep{e}"] + cr.start(s, e)
                    t = np.round((c + rng.uniform(-0.0625, 0.0625, len(c)) + rng.normal(0, 0.1)) * 1000).astype(int)
                    w = np.zeros(x.shape[1] * 20)
                    np.add.at(w, t[(t > 0) & (t < len(w))], 1)
                    w = resample_poly(np.convolve(w, cr.waveform(shape, np.arange(-200, 800) / 1000))[200:200 + len(w)], 1, 20)
                    add = np.outer(occ, w) * a * gain[s, e]
                    D[s, e] = prepare(s, e, x + add - add.mean(0))
            decode(f"artificial {shape} {a} uV, draw {i}", D, "cuts", post, subjects)
            p.append(ns["res"][f"artificial {shape} {a} uV, draw {i}"])
        res["test2_sensitivity"][f"{shape} {a}"] = p
        json.dump(res, open(run / "results.json", "w"), indent=1)
