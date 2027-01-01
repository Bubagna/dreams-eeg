"""Shared parts of the test with the right picture clock: times, EEG, picture targets, sound, ranks and statistics.

Only S09E01-08 (and, for training only, five Season 7 episodes) can be loaded: see check_episode().
Time zero is the start of the film. Picture frame k of clip i is shown at (N * i + 6 + 12 * k) film frames, N = 95 (right clock); the old clock
used 4 s per clip, that is N = 95.904. Sound clips advance by 4 s.
"""
import csv
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

HOME = Path.home() / "dreams"
sys.path.insert(0, str(HOME / "scripts"))
DATA = Path("/srv/projects/DREAMS/data")
NEW = DATA / "CineBrain_v2"
SCRATCH, RUNS = HOME / "scratch", HOME / "runs/cinebrain_clock"
CACHE = RUNS / "cache"
SIG = DATA / "processed/cinebrain_sub01/siglip2/frame_embeddings.npy"
FPS = 24000 / 1001
N_RIGHT, N_OLD = 95.0, 4 * FPS
NC, NF, FS = 269, 8, 100
S9 = [f"S09E{i:02d}" for i in range(1, 9)]
S7_SHIFT = {"S07E01": 1.12, "S07E02": 1.12, "S07E04": 1.92, "S07E07": 1.48, "S07E08": 1.60}
PERSONS = ("sub01", "sub02", "sub06")
LOG_CORRECTION = 0.09  # new minus old start times of the authors, see the protocol


def check_episode(ep):
    assert ep in S9 or ep in S7_SHIFT, ep


def number(ep):
    """0-based episode number in the file order of the dataset."""
    check_episode(ep)
    return int(ep[4:6]) - 1 + (10 if ep.startswith("S09") else 0)


def start_time(person, ep):
    """Start of the film in the raw recording, seconds after the first scanner marker."""
    n = number(ep)
    if person == "sub06":
        with open(SCRATCH / f"sub06_beh/sub06_{n + 1}.csv", encoding="utf-8", errors="replace") as f:
            t = float(next(csv.DictReader(f))["videoStartTime"]) + LOG_CORRECTION
    else:
        with open(NEW / f"rawdata/behavior/sub-00{person[3:]}/run-{n + 1:02d}.csv", encoding="utf-8-sig") as f:
            t = float(next(csv.DictReader(f))["videoStartTime"])
    return t if abs(t - 1.89) < 0.5 else 1.89


def frame_time(N=N_RIGHT, lag=0.0):
    """Film time of the 8 embedded frames of every clip, clip x frame, seconds."""
    return (N * np.arange(NC)[:, None] + 6 + 12 * np.arange(NF)) / FPS + lag


def sound_time():
    return 4.0 * np.arange(NC)[:, None] + 0.25 + 0.5 * np.arange(NF)


def eeg(source, ep):
    """channel x sample at 100 Hz, sample 0 = start of the film."""
    check_episode(ep)
    return np.load(CACHE / f"{source}_{ep}.npy")


def frames(ep):
    n = number(ep)
    return np.load(SIG, mmap_mode="r")[n * 270:n * 270 + NC].astype(np.float64)


@lru_cache(None)
def _envelope():
    return np.load(HOME / "runs/cinebrain_v2/audio_env_new_50hz.npy", mmap_mode="r")


def envelope(ep):
    """Loudness of the centre channel, 50 Hz, film time (j + 0.5) / 50."""
    n = number(ep)
    return _envelope()[n * 270:(n + 1) * 270, 2].astype(np.float64).ravel()


def loudness(ep):
    """clip x frame x 5: loudness at 10 Hz in the 0.5 s around each time of sound_time()."""
    return envelope(ep)[:NC * 200].reshape(NC, NF, 5, 5).mean(-1)


# ---------------------------------------------------------------- ranks and statistics

def pct_rank(S, near=None):
    """R[i, j]: share of the other candidates that the EEG of clip i places below clip j; near: only candidates within that many clips of j."""
    n = len(S)
    if near is None:
        o = np.sort(S, 1)
        lo = np.stack([np.searchsorted(a, b, "left") for a, b in zip(o, S)])
        hi = np.stack([np.searchsorted(a, b, "right") for a, b in zip(o, S)])
        return ((lo + hi) / 2 - 0.5) / (n - 1)
    win, cnt = np.zeros((n, n)), np.zeros(n)
    for d in range(1, near + 1):
        a, b = S[:, :-d], S[:, d:]
        up = (a > b) + 0.5 * (a == b)
        win[:, :-d] += up
        win[:, d:] += 1 - up
        cnt[:-d] += 1
        cnt[d:] += 1
    return win / cnt


def by_shift(R):
    """clip x shift: rank of clip (i + s) mod n for the EEG of clip i."""
    i = np.arange(len(R))
    return np.stack([R[i, (i + s) % len(R)] for s in range(len(R))], 1)


def draws(n_ep, n_draw=20000, seed=0, min_shift=5):
    return np.random.default_rng(seed).integers(min_shift, NC - min_shift + 1, (n_draw, n_ep))


def shift_test(P, n_draw=20000, seed=0):
    """P: person x episode x clip x shift. One shift per episode, the same for all persons, because they saw the same film."""
    prof = P.mean((0, 2))
    d = draws(prof.shape[0], n_draw, seed)
    null = np.mean([prof[e][d[:, e]] for e in range(len(prof))], 0)
    obs = float(prof[:, 0].mean())
    return {"obs": obs, "null_mean": float(null.mean()), "null_sd": float(null.std()), "p": float((1 + (null >= obs - 1e-12).sum()) / (1 + n_draw)),
            "seen80": float(null.mean() + (1.645 + 0.842) * null.std()), "seen80_holm": float(null.mean() + (1.96 + 0.842) * null.std())}


def interval(P, block=20, n_boot=5000, seed=0):
    """Blocks of 20 clips (79 s) drawn again within each episode, the same blocks for all persons."""
    r = P[..., 0].mean(0)
    rng, nb = np.random.default_rng(seed), int(np.ceil(NC / block))
    s = rng.integers(0, NC, (n_boot, len(r), nb))
    i = ((s[..., None] + np.arange(block)) % NC).reshape(n_boot, len(r), -1)[..., :NC]
    v = np.take_along_axis(np.broadcast_to(r, (n_boot, *r.shape)), i, 2).mean((1, 2))
    return [float(q) for q in np.percentile(v, [2.5, 97.5])]


def episode_test(P):
    """t interval with the eight episodes as units, after averaging the persons."""
    from scipy.stats import t
    m = P[..., 0].mean((0, 2))
    se = m.std(ddof=1) / np.sqrt(len(m))
    q = t.ppf(0.975, len(m) - 1)
    return {"ci": [float(m.mean() - q * se), float(m.mean() + q * se)], "p_one_sided": float(t.sf((m.mean() - 0.5) / se, len(m) - 1)), "above": int((m > 0.5).sum())}


def report(S, near=30):
    """S: person x episode x clip x clip similarity (rows EEG, columns pictures)."""
    out = {}
    for name, w in (("episode", None), ("near", near)):
        P = np.stack([[by_shift(pct_rank(s, w)) for s in p] for p in S])
        out[name] = {**shift_test(P), "ci": interval(P), "episodes_as_units": episode_test(P), "per_episode": P[..., 0].mean((0, 2)).round(4).tolist(),
                     "persons": [{**shift_test(P[[k]]), "ci": interval(P[[k]]), "per_episode": P[k, ..., 0].mean(1).round(4).tolist()} for k in range(len(P))] if len(P) > 1 else None}
        out[name]["profile"] = {int(d): float(np.mean([P[:, :, np.arange(max(0, -d), min(NC, NC - d)), d % NC].mean()])) for d in range(-15, 16)}
    return out


def line(name, r):
    a, b = r["episode"], r["near"]
    s = f"{name:44s} rank {a['obs']:.4f} [{a['ci'][0]:.3f}, {a['ci'][1]:.3f}] p {a['p']:.4f} (sd {a['null_sd']:.4f}) | near {b['obs']:.4f} p {b['p']:.4f}"
    if a["persons"]:
        s += " | persons " + " ".join(f"{q['obs']:.4f} (p {q['p']:.3f})" for q in a["persons"])
    return s


def save(name, obj):
    RUNS.mkdir(parents=True, exist_ok=True)
    json.dump(obj, open(RUNS / name, "w"), indent=1)
