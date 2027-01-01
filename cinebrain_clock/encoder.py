"""Repaired encoder (output layer that sees the time course, as "fine" in eeg_moments/net.py), nested leave one episode out.

Usage: encoder.py main | control | sound        Needs a GPU. Network and loss are imported from the earlier code and not changed.
"""
import json
import sys
import time

import numpy as np
import torch
import torch.nn as nn

from base import FS, HOME, NC, NF, N_OLD, N_RIGHT, RUNS, S9, eeg, frame_time, frames, line, loudness, pct_rank, report, save, sound_time
from ridge import SOURCES, Space, group, without_sound

sys.path.insert(0, str(HOME / "eeg_moments"))
import net  # noqa: E402

te = net.te
DEV, WIN, SEEDS = "cuda", 450, range(5)
FROZEN = net.FROZEN
CONFIGS = [(32, 250), (32, 750), (32, 1500), (128, 750)]


class Fine(net.TimedEncoder):
    def __init__(self, c, n_chan=64):
        super().__init__(c, n_chan, "fine")
        self.head = nn.Linear(c["width"] * 45, c["dim"])


def windows(x, first):
    """x: episode x channel x sample; first: (episode, first sample)."""
    ep, s = first
    i = s[:, None] + torch.arange(WIN, device=DEV)
    return x[ep[:, None], :, i].transpose(1, 2)


def train(x, y, start, c, seed, whole):
    """y: episode x frame x dim; start: sample at which the window of each frame begins. Windows start at any frame.
    whole: function from window x frame x dim to the target of the window (mean of the frames, or frames in order)."""
    torch.manual_seed(seed)
    gen = torch.Generator(DEV).manual_seed(seed)
    model = Fine(c).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=c["lr"], weight_decay=c["wd"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / c["warmup"], 0.5 * (1 + np.cos(np.pi * s / c["steps"]))))
    n_ep, last = len(x), (NC - 1) * NF + 1
    model.train()
    for _ in range(c["steps"]):
        ep = torch.randint(n_ep, (c["batch"],), generator=gen, device=DEV)
        fr = torch.randint(last, (c["batch"],), generator=gen, device=DEV)
        t = y[ep[:, None], fr[:, None] + torch.arange(NF, device=DEV)]
        t = whole(t)
        near = (ep[:, None] == ep[None]) & ((fr[:, None] - fr[None]).abs() < c["mask_s"] * 2)
        loss = te.contrastive(model(windows(x, (ep, start[fr])))[:, 0], t, ~near, c)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
    assert np.isfinite(float(loss.detach()))
    return model.eval()


@torch.no_grad()
def predict(model, x, start):
    p = model(windows(x[None], (torch.zeros(NC, dtype=torch.long, device=DEV), start[::NF])))[:, 0]
    return nn.functional.normalize(p, dim=-1).cpu().numpy().astype(np.float64)


def sim(p, y, whole):
    p, y = p - p.mean(0), whole(y)
    y = y - y.mean(0)
    u = lambda v: v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-12)
    return u(p) @ u(y).T


def nested(source, Y, t, configs, extra, whole, drop_sound=False, fixed=None):
    clean = lambda e: without_sound(eeg(source, e).astype(np.float64), e).astype(np.float32) if drop_sound else eeg(source, e)
    x = torch.tensor(np.stack([clean(e)[:, :107700] for e in S9]), device=DEV)
    start = torch.tensor(np.round((t.ravel() - 0.25) * FS).astype(int), device=DEV)
    assert int(start.max()) + WIN <= x.shape[-1] + 400

    def fold(out, cfg, seeds):
        tr = [i for i in range(8) if i not in out]
        sp = Space([Y[S9[i]] for i in tr])
        d = min(cfg[0], Y[S9[0]].shape[-1])
        c = {**FROZEN, **extra, "dim": whole(np.zeros((1, NF, d))).shape[-1], "steps": cfg[1]}
        y = torch.tensor(np.stack([sp(Y[S9[i]], d).reshape(NC * NF, -1) for i in tr]), dtype=torch.float32, device=DEV)
        P = [[predict(m, x[i], start) for i in out] for m in (train(x[tr], y, start, c, s, whole) for s in seeds)]
        return [sim(np.mean([p[k] for p in P], 0), sp(Y[S9[i]], d), whole) for k, i in enumerate(out)]

    S, chosen = [], []
    for o in range(8):
        rest, score = [i for i in range(8) if i != o], []
        for cfg in configs if len(configs) > 1 else ():
            r = {}
            for out in (rest[:2], rest[2:4], rest[4:]):
                r.update(zip(out, (np.diagonal(pct_rank(s)).mean() for s in fold([*out, o], cfg, [0])[:-1])))
            score.append(float(np.mean(list(r.values()))))
        k = int(np.argmax(score)) if score else 0
        chosen.append([*configs[k], round(max(score), 4) if score else None])
        S.append(fold([o], fixed[o] if fixed else configs[k], SEEDS)[0])
    return np.array(S), chosen


if __name__ == "__main__":
    mode, res = sys.argv[1], {}
    jobs = {"main": (("right clock", frame_time(N_RIGHT)), ("old clock", frame_time(N_OLD))), "control": (("loudness", sound_time()),),
            "sound": (("right clock, sound removed", frame_time(N_RIGHT)),)}[mode]
    Y = {e: (loudness if mode == "control" else frames)(e) for e in S9}
    # loudness: target = its time course in the window (40 values of 0.1 s), and similar clips stay among the negatives
    whole = (lambda v: v.mean(1)) if mode != "control" else (lambda v: v.reshape(len(v), -1))
    configs, extra = (CONFIGS, {}) if mode != "control" else ([(5, 250)], {"mask_cos": 1.1})
    for name, t in jobs:
        S, C = [], []
        for s in SOURCES:
            t0 = time.time()
            a, c = nested(s, Y, t, configs, extra, whole, mode == "sound")
            S.append(a), C.append(c)
            print(f"   {s}: {time.time() - t0:.0f} s, choices {c}", flush=True)
        S = np.array(S)
        res[name] = {**report(S), "choices": C}
        res[name + ", group decoder"] = report(group(S))
        print(line(name, res[name])), print(line(name + ", group", res[name + ", group decoder"]), flush=True)
        np.save(RUNS / f"S_encoder_{name.replace(' ', '_').replace(',', '')}.npy", S.astype(np.float32))
        save(f"encoder_{mode}.json", res)
