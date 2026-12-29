"""The encoder and the loss of the CineBrain test (scripts/train_encoder.py), imported and not rewritten, on EEG Moments trials.

What changes, and why it cannot stay: 127 input channels instead of 64; one fixed window of 0-3.5 s after the onset (video of 3 s plus 0.5 s) instead
of windows sliding over a continuous film, hence 6 output frames instead of 8; one target per video instead of one per frame; trials of the same
video are never negatives of each other (before: clips closer than 12 s); no band-pass and no scanner template, because the published trials
are only 3.6 s long, already filtered at 0.1-40 Hz, and were recorded outside the scanner. Referencing, scaling, clipping and channel whitening
are those of clean_episode, with statistics of the training trials of each session.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path.home() / "dreams/scripts"))
import train_encoder as te  # noqa: E402
from emd import N_TRAIN, T0, whitener  # noqa: E402

te.N_FRAME = 6
DEV, N_T = "cuda" if torch.cuda.is_available() else "cpu", 350
FROZEN = json.load(open(Path.home() / "dreams/runs/encoder_final/frozen.json"))["encoder"]


def clean(eeg, t, whiten=0.1, clip=5.0, mask_before=0):
    """trial x channel x 350 samples. mask_before: samples after the onset that are set to zero (test without the onset)."""
    out = np.empty((len(t), eeg.shape[1], N_T), np.float32)
    robust = lambda v: 1.4826 * np.median(np.abs(v), (0, 2), keepdims=True) + 1e-12
    for s in range(1, 9):
        i = np.flatnonzero(t.session == s)
        x, tr = np.nan_to_num(eeg[i[0]:i[-1] + 1, :, T0:T0 + N_T].astype(np.float64)), t.row.to_numpy()[i] < N_TRAIN
        x -= np.median(x[tr], (0, 2), keepdims=True)
        r = robust(x[tr])
        x -= np.median(x / r, 1, keepdims=True) * r
        x = np.clip(x / robust(x[tr]), -clip, clip)
        x = np.einsum("cd,idt->ict", whitener(x[tr], whiten), x)
        x = np.clip(x / robust(x[tr]), -clip, clip)
        x[:, :, :mask_before] = 0
        out[i] = x
    return torch.tensor(out, device=DEV)


class TimedEncoder(te.Encoder):
    """Same layers, but the output layer sees when something happened. The CineBrain encoder averages its features over 0.5 s, applies one output
    layer shared by all frames and averages again, so a response locked to the onset loses its latency. "flat": one output layer on the seven 0.5 s
    frames together. "fine": the same on bins of 100 ms."""

    def __init__(self, c, n_chan, head):
        super().__init__(c, n_chan)
        self.pool = 10 if head == "flat" else 2
        self.head = nn.Linear(c["width"] * (70 // self.pool), c["dim"])

    def forward(self, x):
        c = self.c
        if self.training:
            keep = (torch.rand(len(x), x.shape[1], 1, device=x.device) > c["chan_drop"]).float()
            x = x * keep / (1 - c["chan_drop"]) + c["noise"] * torch.randn_like(x)
        h = self.drop(nn.functional.avg_pool1d(nn.functional.gelu(self.bn1(self.mix1(self.temporal(self.spatial(x))))), 5))
        h = nn.functional.avg_pool1d(nn.functional.gelu(self.bn2(self.mix2(self.depth(h)))), self.pool)
        h = self.drop(nn.functional.gelu(self.bn3(self.frame(h))) + h)
        return self.head(h.flatten(1))[:, None]


class Linear(nn.Module):
    """No hidden layer: 40 ms bins of all channels to the target, trained with the same loss as the encoder."""

    def __init__(self, c, n_chan):
        super().__init__()
        self.drop, self.head = nn.Dropout(c["drop"]), nn.Linear(n_chan * 87, c["dim"])

    def forward(self, x):
        return self.head(self.drop(nn.functional.avg_pool1d(x, 4).flatten(1)))[:, None]


def build(c, n_chan, head):
    return te.Encoder(c, n_chan=n_chan) if head == "mean" else Linear(c, n_chan) if head == "linear" else TimedEncoder(c, n_chan, head)


def fit(X, video, Y, c, seed, avg=0, head="mean"):
    """X: trial x channel x time, video: row in Y of every trial (only training trials), Y: video x dim. avg > 0: every input is the mean
    of 1..avg random trials of the video."""
    torch.manual_seed(seed)
    gen = torch.Generator(DEV).manual_seed(seed)
    model = build(c, X.shape[1], head).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=c["lr"], weight_decay=c["wd"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / c["warmup"], 0.5 * (1 + np.cos(np.pi * s / c["steps"]))))
    video, Y = torch.as_tensor(video, device=DEV), torch.as_tensor(Y, dtype=torch.float32, device=DEV)
    if avg:
        order = torch.argsort(video, stable=True)
        count = torch.bincount(video, minlength=len(Y))
        first = torch.cumsum(count, 0) - count
    model.train()
    for _ in range(c["steps"]):
        i = torch.randint(len(X), (min(c["batch"], len(X)),), generator=gen, device=DEV)
        v, x = video[i], X[i]
        if avg:
            m = torch.randint(1, avg + 1, (len(i), 1), generator=gen, device=DEV)
            extra = order[first[v][:, None] + (torch.rand(len(i), avg, generator=gen, device=DEV) * count[v][:, None]).long()]
            extra[:, 0] = i
            w = (torch.arange(avg, device=DEV)[None] < m).float()
            x = torch.einsum("im,imct->ict", w / w.sum(1, keepdim=True), X[extra])
        p = model(x)
        loss = te.contrastive(p.mean(1), Y[v], v[:, None] != v[None], c)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
    assert np.isfinite(float(loss.detach()))
    return model.eval()


@torch.no_grad()
def predict(model, X):
    """Unit vector per trial."""
    p = torch.cat([model(b).mean(1) for b in X.split(512)])
    return torch.nn.functional.normalize(p, dim=-1).cpu().numpy().astype(np.float64)
