"""Exploratory repeats of the ridge test, each written in the protocol log before it was run. ridge.py is not changed; only the EEG window or the targets are.

Usage: follow.py wide | sound | position | change | more | scan PERSON
wide: EEG from -0.5 to 1 s around each frame. sound: the same, loudness regressed out of the EEG. position: planned window, position in the episode left in the targets.
change: the target is the amount of change of the picture, not its content.
"""
import sys

import numpy as np

import ridge
from base import NC, NF, SCRATCH, number, N_OLD, N_RIGHT, RUNS, S7_SHIFT, S9, frame_time, frames, line, report, save
from ridge import SOURCES, Space, Targets, decode, group, signals

mode, res = sys.argv[1], {}
tag = "_".join(sys.argv[1:])
if mode != "position":
    ridge.LAGS = np.arange(-52, 101, 4)
if mode == "position":
    ridge.Space = lambda train: Space(train, depos=False)
Y = {e: frames(e) for e in S9}


def change(e):
    """clip x 8 x 4: amount of change of the picture in the 32 steps of a clip. The last step covers one film frame only and is replaced by the one before."""
    g = np.load(SCRATCH / "gray_frames.npy", mmap_mode="r")[number(e) * 270:number(e) * 270 + NC].astype(np.float32)
    d = np.log1p(np.abs(np.diff(g, axis=1)).mean((2, 3))).astype(np.float64)
    d[:, 31] = d[:, 30]
    return d.reshape(NC, NF, 4)


def add(name, S, C=None):
    res[name] = {**report(S), "choices": C}
    print(line(name, res[name]), flush=True)
    np.save(RUNS / f"S_follow_{tag}_{name.replace(' ', '_').replace(',', '')}.npy", S.astype(np.float32)) if mode != "scan" else None
    save(f"follow_{tag}.json", res)


if mode in ("wide", "position"):
    T = Targets(Y)
    for name, N in (("right clock", N_RIGHT), ("old clock", N_OLD)):
        S, C = decode(SOURCES, T, frame_time(N))
        add(name, S, C)
        add(name + ", group decoder", group(S))
    S, C = decode(("sub01",), T, frame_time())
    add("right clock, sub01 raw", S, C)
if mode == "sound":
    S, C = decode(SOURCES, Targets(Y), frame_time(), drop_sound=True)
    add("right clock", S, C)
    add("right clock, group decoder", group(S))
if mode == "change":
    T = Targets({e: change(e) for e in S9})
    for name, N, drop in (("right clock, sound removed", N_RIGHT, True), ("right clock", N_RIGHT, False), ("old clock, sound removed", N_OLD, True)):
        S, C = decode(SOURCES, T, frame_time(N), drop_sound=drop)
        add(name, S, C)
        add(name + ", group decoder", group(S))
if mode == "more":
    extra, src = list(S7_SHIFT), ("new1", "sub02")
    S, C = decode(src, Targets(Y), frame_time())
    add("7 episodes", S, C)
    S, C = decode(src, Targets({**Y, **{e: frames(e) for e in extra}}, extra=extra), frame_time())
    add("7 episodes + 5 of Season 7", S, C)
if mode == "scan":
    T, s = Targets(Y), sys.argv[2]
    sig = {s: signals(s, S9)}
    for lag in (-10, -8, -6, -4, -3, -2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2, 3, 4, 6, 8, 10):
        add(f"lag {lag:+.2f}", *decode((s,), T, frame_time(N_RIGHT, lag), sig=sig))
    for N in np.arange(93, 97.01, 0.25):
        add(f"N {N:.2f}", *decode((s,), T, frame_time(N), sig=sig))
