"""How large must a response to the pictures be, to be seen by the ridge test? Usage: inject.py SEED

The EEG of each episode is moved by a random time (at least 60 s, wrapping around), so its own link with the pictures is broken. Then a linear response to the
first 8 picture dimensions is added: each dimension has a random pattern over the electrodes and a bump in time centred at 0.1 to 0.4 s, the same in all
episodes of a person. Size: share of the EEG variance (0.5-40 Hz, after cleaning).
"""
import sys

import numpy as np
from scipy.signal import butter, sosfiltfilt

from base import FS, NC, NF, S9, eeg, frame_time, frames, line, report, save
from ridge import SOURCES, Space, Targets, decode, low

seed, res = int(sys.argv[1]), {}
rng = np.random.default_rng(1000 + seed)
Y = {e: frames(e) for e in S9}
T, sp, t = Targets(Y), Space([Y[e] for e in S9]), frame_time()
hp = butter(4, [0.5, 40], "band", fs=FS, output="sos")
base = {s: {e: eeg(s, e).astype(np.float64) for e in S9} for s in SOURCES}
add = {}
for s in SOURCES:
    for e in S9:
        n = base[s][e].shape[1]
        base[s][e] = np.roll(base[s][e], rng.integers(6000, n - 6000), axis=1)
    A, centre, k = rng.normal(size=(64, 8)), rng.uniform(0.1, 0.4, 8), np.arange(0, 80) / FS
    for e in S9:
        n = base[s][e].shape[1]
        y = sp(Y[e], 8).reshape(NC * NF, 8)
        # each frame stays until the next one
        hold = y[np.clip(np.searchsorted(t.ravel() - 0.25, np.arange(n) / FS, side="right") - 1, 0, NC * NF - 1)].T
        r = np.stack([np.convolve(h, np.exp(-0.5 * ((k - c) / 0.05) ** 2))[:n] for h, c in zip(hold, centre)])
        add[s, e] = sosfiltfilt(hp, A @ (r / r.std(1, keepdims=True)), axis=1)
    g = np.sqrt(np.mean([base[s][e].var() for e in S9]) / np.mean([add[s, e].var() for e in S9]))
    for e in S9:
        add[s, e] *= g
for share in (0.0, 0.0003, 0.001, 0.003, 0.01):
    sig = {s: {e: sosfiltfilt(low, base[s][e] + np.sqrt(share) * add[s, e], axis=1) for e in S9} for s in SOURCES}
    S, C = decode(SOURCES, T, t, sig=sig)
    res[f"{share}"] = {**report(S), "choices": C}
    print(line(f"seed {seed} share {share}", res[f"{share}"]), flush=True)
    save(f"inject_{seed}.json", res)
