"""What does chance give when the models are trained again? Usage: null.py ridge|encoder FIRST LAST

The EEG of each episode is moved by a random time (at least 60 s, wrapping around), the same for all persons, before any training. Run -1 does not move it.
"""
import json
import sys

import numpy as np

from base import FS, RUNS, S9, eeg, frame_time, frames, line, report, save

kind, first, last = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
Y, t = {e: frames(e) for e in S9}, frame_time()
if kind == "ridge":
    from ridge import SOURCES, Targets, decode, signals
    T = Targets(Y)
    base = {s: signals(s, T.test + T.extra, False) for s in SOURCES}
else:
    import encoder
    SOURCES, plain = encoder.SOURCES, encoder.eeg
    chosen = json.load(open(RUNS / "encoder_main.json"))["right clock"]["choices"]

for run in range(first, last):
    if (RUNS / f"null_{kind}_{run}.json").exists():
        continue
    rng = np.random.default_rng(50000 + max(run, 0))
    move = {e: 0 if run < 0 else int(rng.integers(60 * FS, 1000 * FS)) for e in S9}
    if kind == "ridge":
        S, _ = decode(SOURCES, T, t, sig={s: {e: np.roll(base[s][e], move[e], axis=1) for e in S9} for s in SOURCES})
    else:
        encoder.eeg = lambda s, e: np.roll(plain(s, e), move[e], axis=1)
        S = np.array([encoder.nested(s, Y, t, [encoder.CONFIGS[0]], {}, lambda v: v.mean(1), fixed=[tuple(c[:2]) for c in chosen[k]])[0]
                      for k, s in enumerate(SOURCES)])
    r = report(S)
    print(line(f"{kind} {run}", r), flush=True)
    save(f"null_{kind}_{run}.json", {**r, "move": move})
