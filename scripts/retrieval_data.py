"""EEG and video targets of season 9 as continuous episodes, for EEG-to-clip retrieval.

Consecutive clips are contiguous, so every episode is one recording of 269 * 4 s and the SigLIP frames (0.25, 0.75, ... s of
each clip) form a regular 2 Hz grid. Training can therefore use windows that start at any frame, not only at clip borders.
"""
import numpy as np
import pandas as pd
from scipy.signal import butter, resample_poly, sosfiltfilt

from common import FS, OUT

TRAIN_EP, TEST_EP = list(range(11, 19)), [19, 20]
N_CLIP, N_FRAME = 269, 8
FS_NET = 100
SPF = FS_NET // 2  # EEG samples per video frame
TR = round(0.8 * FS)  # residual scanner artefacts repeat every fMRI volume


def load_index():
    t = pd.read_csv(OUT / "index_s9.csv", usecols=lambda c: c != "caption")
    assert (t.groupby("episode_number").size() == N_CLIP).all() and (t.row == np.arange(len(t))).all()
    assert set(t[t.split == "train"].episode_number) == set(TRAIN_EP) and set(t[t.split == "test"].episode_number) == set(TEST_EP)
    return t


def clean_episode(x, low, high, clip=5.0, whiten=0.0):
    """x: channel x sample at 200 Hz, uV. No labels are used, only the statistics of the episode itself."""
    x = x.astype(np.float64)
    x -= np.median(x, 1, keepdims=True)
    x = sosfiltfilt(butter(4, [low, high], "band", fs=FS, output="sos"), x, axis=1)
    n = x.shape[1] // TR * TR
    template = np.median(x[:, :n].reshape(len(x), -1, TR), 1)
    x -= np.tile(template, (1, x.shape[1] // TR + 1))[:, : x.shape[1]]
    robust = lambda v: 1.4826 * np.median(np.abs(v), 1, keepdims=True) + 1e-6
    x -= np.median(x / robust(x), 0) * robust(x)  # common median reference, in units of each channel's own noise
    x = np.clip(x / robust(x), -clip, clip)
    x = resample_poly(x, FS_NET, FS, axis=1)
    if whiten > 0:
        c = np.cov(x)
        c = (1 - whiten) * c + whiten * np.trace(c) / len(c) * np.eye(len(c))
        w, v = np.linalg.eigh(c)
        x = v @ np.diag(w ** -0.5) @ v.T @ x
        x = np.clip(x / robust(x), -clip, clip)
    return x.astype(np.float32)


def load_eeg(episodes, **kw):
    """episode x channel x sample at 100 Hz."""
    t, raw = load_index(), np.load(OUT / "eeg_s9_200hz_uv.npy", mmap_mode="r")
    out = []
    for e in episodes:
        rows = t.row[t.episode_number == e].to_numpy()
        out.append(clean_episode(np.concatenate(list(raw[rows]), axis=1), **kw))
    return np.stack(out)


def load_frames(episodes):
    """episode x frame (2 Hz) x 1152, unit norm."""
    t, f = load_index(), np.load(OUT / "siglip2/frame_embeddings.npy", mmap_mode="r")
    return np.stack([f[t.siglip_row[t.episode_number == e].to_numpy()].reshape(N_CLIP * N_FRAME, -1) for e in episodes])


class TargetSpace:
    """Centre and PCA fitted on training frames only; shrinks the whitening so that weak directions do not dominate."""

    def __init__(self, frames, dim, power):
        x = frames.reshape(-1, frames.shape[-1]).astype(np.float64)
        self.mean = x.mean(0)
        w, v = np.linalg.eigh(np.cov((x - self.mean).T))
        w, v = w[::-1][:dim], v[:, ::-1][:, :dim]
        self.proj = v * w ** (-power / 2)

    def __call__(self, frames):
        return ((frames - self.mean) @ self.proj).astype(np.float32)


def cv_folds(episodes=TRAIN_EP):
    """Two whole episodes held out per fold, so the candidate set has the size of the test set."""
    half = len(episodes) // 2
    return [([e for e in episodes if e not in (a, b)], [a, b]) for a, b in zip(episodes[:half], episodes[half:])]
