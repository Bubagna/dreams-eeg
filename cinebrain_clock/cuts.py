"""Scene cuts on the right clock, with the analyses of cut_response.py (C1) and cut_response4.py (C2) unchanged. Usage: cuts.py old|new

The old modules are imported; only the cut times, the start times and the list of persons are replaced before they are used.
"old" uses the old times and must repeat the old numbers.
"""
import json
import sys

import numpy as np

import base
from base import FPS, HOME, N_RIGHT, PERSONS, SCRATCH, save, start_time

which = sys.argv[1]
import cut_response as cr  # noqa: E402

cr.SUBJ = PERSONS
old = {e: cr.cuts[f"ep{e}"] for e in cr.EP}


def film_time(cut, N):
    """cut: time in the file of find_cuts.py (8 frames per second, 32 per clip). Middle between the last old and the first new frame, film seconds."""
    j = np.round((cut + 0.0625) * 8).astype(int)
    t = lambda k: (N * (k // 32) + 3 * (k % 32)) / FPS
    return (t(j) + t(j - 1)) / 2


def set_times(N):
    cr.cuts = {f"ep{e}": film_time(old[e], N) for e in cr.EP}


if which == "new":
    set_times(N_RIGHT)
    cr.start = lambda s, e, source="file": start_time(s, f"S09E{e:02d}")
print(which, "start", {s: [round(cr.start(s, e), 3) for e in cr.EP] for s in PERSONS}, "| cuts", sum(len(cr.cuts[f"ep{e}"]) for e in cr.EP),
      "| moved by (s, episode 1, first and last)", [round(float(cr.cuts["ep1"][i] - old[1][i]), 2) for i in (0, -1)], flush=True)
res, rng = {}, np.random.default_rng(0)

main = {}
for s in PERSONS:
    main[s] = []
    for e in cr.EP:
        y, good = cr.load(s, e)
        t0 = cr.start(s, e)
        main[s].append(cr.Episode(y, good, cr.impulses(cr.cuts[f"ep{e}"] + t0, y.shape[1]), cr.audio(e, t0, y.shape[1]), rng))
res["C1"] = cr.Test(main, cr.OCC).report("C1 occipital, 50-350 ms, three persons")
for s in PERSONS:
    res[f"C1 {s}"] = cr.Test({s: main[s]}, cr.OCC).report(f"C1 {s}")
res["C1 whole scalp (exploratory)"] = cr.Test(main, cr.SCALP).report("whole scalp (exploratory)")
save(f"cuts_{which}.json", res)
np.savez(base.RUNS / f"cuts_{which}_responses.npz", lags=cr.CUT_L / 100, pos=cr.pos, **{s: np.stack([E.true for E in main[s]]).mean(0) for s in PERSONS},
         **{f"{s}_sd": np.stack([E.null[:500] for E in main[s]]).mean(0).std(0) for s in PERSONS})

src = open(HOME / "scripts/cut_response4.py").read().split('decode("cuts, sound left in')[0]
mark = "res[name] = {"
assert src.count(mark) == 1
src = src.replace(mark, 'CURVE[name] = {"near_s": (near / FS).tolist(), "r": m.tolist(), "null_mean": float(q.mean()), "null_sd": float(q.std())}\n    ' + mark)
ns = {"__name__": "cut_response4", "CURVE": {}}
exec(src, ns)
decode, post, n, f = ns["decode"], ns["sets"]["posterior half (y < 0)"], ns["n"], ns["f"]
decode("C2 cuts, sound removed, posterior half", ns["XR"], "cuts", post, PERSONS)
for s in PERSONS:
    decode(f"C2 {s}", ns["XR"], "cuts", post, (s,))
decode("cuts, sound removed, frontal", ns["XR"], "cuts", ns["sets"]["frontal (y > 60 mm)"], PERSONS)
decode("envelope, posterior half", ns["X"], "envelope", post, PERSONS)

# amount of change of the picture, continuous
g = np.load(SCRATCH / "gray_frames.npy", mmap_mode="r")
move = {e: np.log1p(np.abs(np.diff(np.asarray(g[(9 + e) * 270:(10 + e) * 270]).astype(np.float32), axis=1)).mean((2, 3))[:, :31]) for e in cr.EP}  # clip x step


def change(s, e, N):
    t = ((N * np.arange(270))[:, None] + 3 * np.arange(31) + 1.5).ravel() / FPS + cr.start(s, e)
    o = np.argsort(t)
    return f(np.interp(np.arange(n) / 50, t[o], move[e].ravel()[o]))


clock = N_RIGHT if which == "new" else base.N_OLD
for s in PERSONS:
    for e in cr.EP:
        ns["T"][s, e]["change"] = change(s, e, clock)
decode("change of the picture, sound removed, posterior half", ns["XR"], "change", post, PERSONS)
for s in PERSONS:
    decode(f"change {s}", ns["XR"], "change", post, (s,))
res["C2"] = {**ns["res"]}
if which == "new":
    for N in np.arange(92, 98.01, 0.25):
        for s in PERSONS:
            for e in cr.EP:
                ev = np.round((film_time(old[e], N) + cr.start(s, e)) * 50).astype(int).clip(0, n - 1)
                ns["T"][s, e]["scan"] = f(ns["target"].__globals__["gaussian_filter1d"](np.bincount(ev, minlength=n).astype(float), 2))
                ns["T"][s, e]["scan change"] = change(s, e, N)
        decode(f"scan cuts N {N:.2f}", ns["XR"], "scan", post, PERSONS)
        decode(f"scan change N {N:.2f}", ns["XR"], "scan change", post, PERSONS)
    res["scan"] = {k: v for k, v in ns["res"].items() if k.startswith("scan")}
res["curves"] = {k: v for k, v in ns["CURVE"].items() if not k.startswith("scan")}
save(f"cuts_{which}.json", res)
