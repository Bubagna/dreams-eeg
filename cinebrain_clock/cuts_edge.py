"""Check of an error in the old decoder of the cuts (target() in cut_response3.py): cuts that fall after the end of the recording were moved to its last sample.

Counts them, and repeats C2 with those cuts dropped, for the old and the new times, then the scan over frames per clip.
"""
import json
import sys

import numpy as np
from scipy.ndimage import gaussian_filter1d

from base import FPS, HOME, N_RIGHT, PERSONS, save, start_time

import cut_response as cr  # noqa: E402

cr.SUBJ = PERSONS
old, old_start = {e: cr.cuts[f"ep{e}"] for e in cr.EP}, cr.start


def film_time(cut, N):
    j = np.round((cut + 0.0625) * 8).astype(int)
    t = lambda k: (N * (k // 32) + 3 * (k % 32)) / FPS
    return (t(j) + t(j - 1)) / 2


new_start = lambda s, e, source="file": start_time(s, f"S09E{e:02d}")
res = {}
for which in ("old", "new"):
    if which == "new":
        cr.start = new_start
    src = open(HOME / "scripts/cut_response4.py").read().split('decode("cuts, sound left in')[0]
    for m in ("cut_response3",):
        sys.modules.pop(m, None)
    ns = {"__name__": "cut_response4"}
    exec(src, ns)
    n, f, post = ns["n"], ns["f"], ns["sets"]["posterior half (y < 0)"]
    start = old_start if which == "old" else new_start

    def put(key, N, drop):
        lost = 0
        for s in PERSONS:
            for e in cr.EP:
                t = (old[e] if N is None else film_time(old[e], N)) + start(s, e)
                i = np.round(t * 50).astype(int)
                lost += int((i > n - 1).sum())
                i = i[i < n - 50] if drop else i.clip(0, n - 1)
                ns["T"][s, e][key] = f(gaussian_filter1d(np.bincount(i, minlength=n).astype(float), 2))
        return lost

    clock = None if which == "old" else N_RIGHT
    lost = put("kept", clock, False)
    put("dropped", clock, True)
    print(f"== {which} times: cuts after the end of the recording, all persons: {lost}")
    res[f"{which} lost"] = lost
    for key in ("kept", "dropped"):
        ns["decode"](f"{which} times, late cuts {key}", ns["XR"], key, post, PERSONS)
        for s in PERSONS:
            ns["decode"](f"{which} times, late cuts {key}, {s}", ns["XR"], key, post, (s,))
    if which == "new":
        for N in (*np.arange(93, 98.01, 0.25), 94.9, 94.95, 95.05, 95.1):
            put("scan", N, True)
            ns["decode"](f"scan N {N:.2f}", ns["XR"], "scan", post, PERSONS)
    res[which] = ns["res"]
    save("cuts_edge.json", res)
