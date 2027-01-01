"""Second computation of the encoder number at the right clock, with separate code: no function of base.py, ridge.py, encoder.py or of the older scripts.

EEG and picture targets are prepared by the code of second.py (own filter, average reference, no whitening of the electrodes; heartbeat cleaning of subjects 2 and 6 read from file).
The network is written again: electrodes mixed to 32 signals, filters in time, two poolings, one output layer that sees 45 bins of 0.1 s in order. Same loss by definition
(contrastive, temperature 0.1, clips of the same episode closer than 12 s are not negatives). Differences: no exclusion of similar pictures, settings chosen with two inner folds instead of three,
three seeds in place of five, position removed with a Gaussian smoother. So the number should be close, not equal.
Usage: second_encoder.py [FRAMES_PER_CLIP]
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter1d
from scipy.stats import rankdata
from torch import nn

text = open(Path(__file__).with_name("second.py")).read()
exec(text.split("pictures = np.load")[0])  # recording(), start times, constants of the second code


def grid100(who, k):
    x, fs, t0 = recording(who, k)
    x = x - np.median(x, axis=1)[:, None]
    n = x.shape[1]
    f = np.fft.rfftfreq(n, 1 / fs)
    gain = np.clip((f - 0.35) / 0.3, 0, 1) * np.clip((44.0 - f) / 6, 0, 1)
    keep = int(round(n / fs * 100))
    m = keep // 2 + 1
    y = np.fft.irfft((np.fft.rfft(x, axis=1) * gain)[:, :m] * np.exp(2j * np.pi * f[:m] * t0), n=keep, axis=1)
    j = keep // 80 * 80
    y = y - np.tile(np.median(y[:, :j].reshape(64, -1, 80), axis=1), keep // 80 + 1)[:, :keep]
    y = y / np.percentile(np.abs(y), 68, axis=1)[:, None]
    y = np.clip(y - y.mean(0), -5, 5)
    return (y / y.std(1)[:, None])[:, :107700].astype(np.float32)


pictures = np.load(data / "processed/cinebrain_sub01/siglip2/frame_embeddings.npy", mmap_mode="r")
V = {k: np.array(pictures[2700 + 270 * (k - 1): 2700 + 270 * (k - 1) + 269], dtype=float) for k in range(1, 9)}
V = {k: v - v.reshape(-1, 1152).mean(0) for k, v in V.items()}
first = torch.tensor(np.rint(np.array([(clock * i + 12 * j) * SEC for i in range(269) for j in range(8)]) * 100).astype(int), device=dev)


def targets(train, d):
    template = gaussian_filter1d(np.mean([V[k].mean(1) for k in train], 0), 8, axis=0, mode="nearest")
    stack = torch.tensor(np.concatenate([V[k].reshape(-1, 1152) for k in train]), device=dev)
    _, s, vt = torch.linalg.svd(stack.T @ stack)
    P = vt[:d].T / (s[:d] / len(stack)) ** 0.25
    return {k: (torch.tensor(V[k] - template[:, None], device=dev).reshape(2152, 1152) @ P).float() for k in V}


class Net(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.mix = nn.Conv1d(64, 32, 1, bias=False)
        self.time = nn.Sequential(nn.Conv1d(32, 64, 25, padding=12, groups=32, bias=False), nn.Conv1d(64, 64, 1, bias=False), nn.BatchNorm1d(64), nn.GELU(), nn.AvgPool1d(5), nn.Dropout(0.5))
        self.deep = nn.Sequential(nn.Conv1d(64, 64, 9, padding=4, groups=64, bias=False), nn.Conv1d(64, 64, 1, bias=False), nn.BatchNorm1d(64), nn.GELU(), nn.AvgPool1d(2))
        self.last = nn.Sequential(nn.Conv1d(64, 64, 3, padding=1, groups=64), nn.BatchNorm1d(64), nn.GELU(), nn.Dropout(0.5))
        self.out = nn.Linear(64 * 45, d)

    def forward(self, x):
        if self.training:
            x = x * (torch.rand(x.shape[0], 64, 1, device=x.device) > 0.1) / 0.9 + 0.1 * torch.randn_like(x)
        h = self.deep(self.time(self.mix(x)))
        return self.out((h + self.last(h)).flatten(1))


def learn(E, T, train, d, steps, seed):
    torch.manual_seed(1000 + seed)
    m, X, Y = Net(d).to(dev), torch.stack([E[k] for k in train]), torch.stack([T[k] for k in train])
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=0.05)
    for step in range(steps):
        for g in opt.param_groups:
            g["lr"] = 1e-3 * min((step + 1) / 100, 0.5 * (1 + np.cos(np.pi * step / steps)))
        e, f = torch.randint(len(train), (256,), device=dev), torch.randint(268 * 8 + 1, (256,), device=dev)
        x = X[e[:, None], :, first[f][:, None] + torch.arange(450, device=dev)].transpose(1, 2)
        y = F.normalize(Y[e[:, None], f[:, None] + torch.arange(8, device=dev)].mean(1), dim=1)
        logit = F.normalize(m(x), dim=1) @ y.T / 0.1
        close = (e[:, None] == e) & ((f[:, None] - f).abs() < 24) & ~torch.eye(256, dtype=torch.bool, device=dev)
        logit = logit.masked_fill(close, -1e4)
        want = torch.arange(256, device=dev)
        loss = (F.cross_entropy(logit, want) + F.cross_entropy(logit.T, want)) / 2
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
    return m.eval()


def rank_of(models, E, T, k):
    with torch.no_grad():
        x = E[k][:, first[::8][:, None] + torch.arange(450, device=dev)].transpose(0, 1)
        p = sum(F.normalize(m(x), dim=1) for m in models).cpu().double().numpy()
    y = T[k].reshape(269, 8, -1).mean(1).cpu().double().numpy()
    p, y = p - p.mean(0), y - y.mean(0)
    s = (p @ y.T) / np.outer(np.linalg.norm(p, axis=1), np.linalg.norm(y, axis=1))
    return (np.apply_along_axis(rankdata, 1, s) - 1) / 268


options, rows = [(32, 250), (32, 750), (32, 1500), (128, 750)], {}
for who in ("1", "2", "6"):
    E = {k: torch.tensor(grid100(who, k), device=dev) for k in range(1, 9)}
    picked = []
    for o in range(1, 9):
        rest = [k for k in range(1, 9) if k != o]
        score = []
        for d, steps in options:
            r = []
            for held in (rest[::2], rest[1::2]):
                tr = [k for k in rest if k not in held]
                T = targets(tr, d)
                m = learn(E, T, tr, d, steps, 0)
                r += [rank_of([m], E, T, k).diagonal().mean() for k in held]
            score.append(np.mean(r))
        d, steps = options[int(np.argmax(score))]
        picked.append((d, steps))
        T = targets(rest, d)
        R = rank_of([learn(E, T, rest, d, steps, s) for s in range(3)], E, T, o)
        rows[who, o] = [np.mean([R[i, (i + s) % 269] for i in range(269)]) for s in range(269)]
    print(who, "mean rank", round(float(np.mean([rows[who, o][0] for o in range(1, 9)])), 4), [round(float(rows[who, o][0]), 3) for o in range(1, 9)], picked, flush=True)

rng = np.random.RandomState(78)
result = {}
for name, who in (("pooled", ("1", "2", "6")), ("1", ("1",)), ("2", ("2",)), ("6", ("6",))):
    m = np.array([np.mean([rows[w, o] for w in who], 0) for o in range(1, 9)])
    true = m[:, 0].mean()
    chance = np.array([np.mean([m[o, rng.randint(5, 265)] for o in range(8)]) for _ in range(10000)])
    result[name] = {"rank": float(true), "p": float((1 + (chance >= true).sum()) / 10001), "sd": float(chance.std()), "around_zero": [float(m[:, s].mean()) for s in (-3, -2, -1, 0, 1, 2, 3)]}
    print(name, result[name])
json.dump(result, open(home / f"runs/cinebrain_clock/second_encoder_{clock:g}.json", "w"), indent=1)
