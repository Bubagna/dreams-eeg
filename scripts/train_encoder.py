"""Compact EEG encoder trained contrastively towards SigLIP frame embeddings; leave-episodes-out trials on the training episodes.

Usage: train_encoder.py sanity
       train_encoder.py cv CONFIGS.json OUT.jsonl     (list of {"name": ..., overrides}; finished names are skipped)
The test episodes are never loaded here, see final_test.py.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import uniform_filter1d

from retrieval_data import N_CLIP, N_FRAME, SPF, TRAIN_EP, TargetSpace, cv_folds, load_eeg, load_frames
from retrieval_metrics import evaluate, paired, rank_matrices, shift_test, summary
from train_ridge import position_features, ridge_fit, scores

DEV = "cuda"
DEFAULT = dict(
    low=0.5, high=40, whiten=0.1, window_norm=False,          # EEG
    dim=128, power=0.5, depos=True,                           # targets: PCA size, whitening strength, remove position in episode
    post=0.5,                                                 # seconds of EEG after the end of the clip (response delay)
    spatial=32, width=64, k1=25, k2=9, nonlin="gelu", drop=0.5, chan_drop=0.1, noise=0.1, time_mask=0.0,
    lr=1e-3, wd=0.05, batch=256, steps=1500, warmup=100, tau=0.1, soft=0.0, soft_tau=0.1, mask_s=12.0, mask_cos=0.8,
    frame_loss=0.0, reg=0.0, loss_on="mean", local_s=0.0, pairing="true", train_clips=None, train_from=None)


class Encoder(nn.Module):
    """Spatial filters, temporal filters, two pooling stages down to one vector per 0.5 s video frame."""

    def __init__(self, c, n_chan=64):
        super().__init__()
        s, w = c["spatial"], c["width"]
        self.c = c
        self.spatial = nn.Conv1d(n_chan, s, 1, bias=False)
        self.temporal = nn.Conv1d(s, 2 * s, c["k1"], padding=c["k1"] // 2, groups=s, bias=False)
        self.mix1, self.bn1 = nn.Conv1d(2 * s, w, 1, bias=False), nn.BatchNorm1d(w)
        self.depth, self.mix2, self.bn2 = nn.Conv1d(w, w, c["k2"], padding=c["k2"] // 2, groups=w, bias=False), nn.Conv1d(w, w, 1, bias=False), nn.BatchNorm1d(w)
        self.frame = nn.Conv1d(w, w, 3, padding=1, groups=w)
        self.bn3, self.drop = nn.BatchNorm1d(w), nn.Dropout(c["drop"])
        self.head = nn.Linear(w, c["dim"])

    def forward(self, x):
        c = self.c
        if c["window_norm"]:
            x = (x - x.mean(-1, keepdim=True)) / (x.std(-1, keepdim=True) + 0.1)
        if self.training:
            keep = (torch.rand(len(x), x.shape[1], 1, device=x.device) > c["chan_drop"]).float()
            x = x * keep / (1 - c["chan_drop"]) + c["noise"] * torch.randn_like(x)
            if c["time_mask"] > 0:
                t0 = torch.rand(len(x), 1, 1, device=x.device) * (1 - c["time_mask"])
                pos = torch.linspace(0, 1, x.shape[-1], device=x.device)[None, None]
                x = x * ~((pos >= t0) & (pos < t0 + c["time_mask"]))
        h = self.bn1(self.mix1(self.temporal(self.spatial(x))))
        if c["nonlin"] == "power":
            h = torch.log(F.avg_pool1d(h ** 2, 5) + 1e-3)
        else:
            h = F.avg_pool1d(F.gelu(h), 5)
        h = self.drop(h)
        h = F.avg_pool1d(F.gelu(self.bn2(self.mix2(self.depth(h)))), SPF // 5)
        h = self.drop(F.gelu(self.bn3(self.frame(h))) + h)
        return self.head(h[..., :N_FRAME].transpose(1, 2))


def windows(eeg, ep, frame, c):
    n = 4 * 2 * SPF + round(c["post"] * 2 * SPF)
    t = frame[:, None] * SPF + torch.arange(n, device=eeg.device)
    return eeg[ep[:, None], :, t.clamp(max=eeg.shape[-1] - 1)].transpose(1, 2)


def contrastive(p, y, valid, c):
    """Symmetric cross entropy; near-duplicate clips are removed from the negatives, optionally the targets are soft."""
    p, y = F.normalize(p, dim=-1), F.normalize(y, dim=-1)
    logits, sim = p @ y.T / c["tau"], y @ y.T
    eye = torch.eye(len(p), dtype=torch.bool, device=p.device)
    keep = eye | (valid & (sim < c["mask_cos"]))
    logits, target = logits.masked_fill(~keep, -1e4), eye.float()
    if c["soft"] > 0:
        target = (1 - c["soft"]) * target + c["soft"] * (sim / c["soft_tau"]).masked_fill(~keep, -1e4).softmax(-1)
    loss = lambda l, t: -(t * l.log_softmax(-1)).sum(-1).mean()
    return (loss(logits, target) + loss(logits.T, target.T / target.T.sum(-1, keepdim=True))) / 2


def pair_index(n_ep, pairing, rng):
    """Which clip's video goes with the EEG of each clip, episode x clip (as flat clip numbers)."""
    idx = np.arange(n_ep * N_CLIP).reshape(n_ep, N_CLIP)
    if pairing == "shuffled":
        idx = rng.permutation(idx.ravel()).reshape(n_ep, N_CLIP)
    elif pairing == "shifted":
        idx = np.stack([np.roll(r, rng.integers(20, N_CLIP - 20)) for r in idx])
    return idx


def train(eeg, Y, c, seed, val=None, every=250, start_frames=None):
    """eeg: episode x channel x sample, Y: episode x frame x dim (torch, on DEV). val: function called every `every` steps."""
    torch.manual_seed(seed)
    gen, rng = torch.Generator(DEV).manual_seed(seed), np.random.default_rng(seed)
    n_ep = len(eeg)
    if start_frames is None:
        start_frames = torch.tensor([(e, f) for e in range(n_ep) for f in range((N_CLIP - 1) * N_FRAME + 1)], device=DEV)
    if c["pairing"] != "true":  # broken pairs exist only on the clip grid
        idx = torch.tensor(pair_index(n_ep, c["pairing"], rng), device=DEV)
        Yc = Y.reshape(n_ep * N_CLIP, N_FRAME, -1)
        start_frames = start_frames[start_frames[:, 1] % N_FRAME == 0]
    model = Encoder(c).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=c["lr"], weight_decay=c["wd"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / c["warmup"], 0.5 * (1 + np.cos(np.pi * s / c["steps"]))))
    curve = []
    for step in range(1, c["steps"] + 1):
        model.train()
        ep, fr = start_frames[torch.randint(len(start_frames), (min(c["batch"], len(start_frames)),), generator=gen, device=DEV)].T
        if c["pairing"] == "true":
            y = Y[ep[:, None], fr[:, None] + torch.arange(N_FRAME, device=DEV)]
        else:
            y = Yc[idx[ep, fr // N_FRAME]]
        p = model(windows(eeg, ep, fr, c))
        near = (ep[:, None] == ep[None]) & ((fr[:, None] - fr[None]).abs() < c["mask_s"] * 2)
        flat = (lambda v: v.mean(1)) if c["loss_on"] == "mean" else (lambda v: F.normalize(v, dim=-1).flatten(1))
        loss = contrastive(flat(p), flat(y), ~near, c)
        if c["frame_loss"] > 0:
            k = rng.integers(N_FRAME)
            loss = loss + c["frame_loss"] * contrastive(p[:, k], y[:, k], ~near, c)
        if c["reg"] > 0:
            loss = loss + c["reg"] * (1 - F.cosine_similarity(p.mean(1), y.mean(1)).mean())
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if val and (step % every == 0 or step == c["steps"]):
            curve.append((step, float(loss.detach()), val(model)))
    assert np.isfinite(float(loss.detach()))
    return model, curve


@torch.no_grad()
def predict(model, eeg, c):
    """clip x frame x dim on the clip grid."""
    model.eval()
    ep = torch.arange(len(eeg), device=DEV).repeat_interleave(N_CLIP)
    fr = torch.arange(N_CLIP, device=DEV).repeat(len(eeg)) * N_FRAME
    return torch.cat([model(windows(eeg, e, f, c)) for e, f in zip(ep.split(256), fr.split(256))]).float().cpu().numpy()


class Targets:
    """PCA space of the training frames, optionally without what the position in the episode already predicts."""

    def __init__(self, frames, c):
        self.space, self.fit, self.local = TargetSpace(frames, c["dim"], c["power"]), None, c["local_s"]
        if c["depos"]:
            Y = self.space(frames).reshape(len(frames), N_CLIP, N_FRAME, -1).mean(2)
            self.fit = ridge_fit(position_features(len(frames)).reshape(-1, 25), Y.reshape(-1, c["dim"]).astype(np.float64), [1.0])[0]

    def __call__(self, frames):
        Y = self.space(frames)
        if self.fit:
            mx, my, w = self.fit
            t = (position_features(1)[0] - mx) @ w + my
            Y = Y - np.repeat(t, N_FRAME, 0)[None].astype(np.float32)
        if self.local:  # keep only what differs from the surrounding minute or so
            Y = Y - uniform_filter1d(Y, round(self.local * 2) + 1, axis=1, mode="nearest")
        return Y


def position_matched(score):
    """Rank of the video at the same position of the other episode, among that episode's videos (two episodes)."""
    n = N_CLIP
    swapped = np.block([[score[:n, n:], score[:n, :n]], [score[n:, n:], score[n:, :n]]])
    R = rank_matrices(swapped, n)["episode"]
    return summary(np.diag(R), n)


def judge(pred, target, level="mean"):
    s = scores(pred, target, level)
    m = evaluate(s, N_CLIP)
    R = rank_matrices(s, N_CLIP)["episode"]
    m["shift"] = shift_test(R, N_CLIP, N_CLIP, 2000)["pct"]
    m["matched"] = position_matched(s)["pct"]
    m["local"] = float(np.mean([summary(paired(R, N_CLIP, (k, k)), N_CLIP)["pct"] for k in (-8, -7, -6, -5, 5, 6, 7, 8)]))
    return m


_eeg = {}


def eeg_for(c, episodes=TRAIN_EP):
    key = (c["low"], c["high"], c["whiten"], tuple(episodes))
    if key not in _eeg:
        _eeg[key] = load_eeg(episodes, low=c["low"], high=c["high"], whiten=c["whiten"])
    return _eeg[key]


def run_cv(c, frames, seeds=(0,)):
    eeg, res = torch.tensor(eeg_for(c), device=DEV), []
    at = lambda eps: [TRAIN_EP.index(e) for e in eps]
    for tr, va in cv_folds():
        T = Targets(frames[at(tr)], c)
        Y = T(frames)
        target = Y[at(va)].reshape(-1, N_FRAME, c["dim"])
        for seed in seeds:
            def val(model):
                p = predict(model, eeg[at(va)], c)
                return {lv: judge(p, target, lv) for lv in ("mean", "seq")}
            _, curve = train(eeg[at(tr)], torch.tensor(Y[at(tr)], device=DEV), c, seed, val)
            res.append(curve)
    return res


def average(res):
    """Mean over folds and seeds per checkpoint."""
    rows = []
    for i, (step, _, _) in enumerate(res[0]):
        for lv in ("mean", "seq"):
            ms = [r[i][2][lv] for r in res]
            g = lambda *k: float(np.mean([m[k[0]] if len(k) == 1 else m[k[0]][k[1]] for m in ms]))
            rows.append(dict(step=step, level=lv, loss=float(np.mean([r[i][1] for r in res])), pct_ep=g("episode", "pct"), matched=g("matched"), local=g("local"),
                             pct_all=g("all", "pct"), top1=g("all", "top1"), top5=g("all", "top5"), top10=g("all", "top10"), med=g("all", "medrank"),
                             folds=[round(m["episode"]["pct"], 3) for m in ms]))
    return rows


def show(r):
    return (f"step {r['step']:5d} {r['level']:4s} loss {r['loss']:.3f} pct_ep {r['pct_ep']:.4f} matched {r['matched']:.4f} local {r['local']:.4f} pct_all {r['pct_all']:.4f} "
            f"top1 {r['top1']:.4f} top5 {r['top5']:.4f} top10 {r['top10']:.4f} med {r['med']:.0f} {r['folds']}")


def sanity(frames):
    """Memorise 64 clips without regularisation; shapes, NaN and speed."""
    c = {**DEFAULT, "drop": 0.0, "chan_drop": 0.0, "noise": 0.0, "wd": 0.0, "steps": 400, "batch": 64, "mask_s": 0.1, "mask_cos": 1.1}
    eeg = torch.tensor(eeg_for(c), device=DEV)
    Y = Targets(frames, c)(frames)
    print("eeg", tuple(eeg.shape), "finite", bool(torch.isfinite(eeg).all()), "sd", float(eeg.std()), "max", float(eeg.abs().max()), "| targets", Y.shape, bool(np.isfinite(Y).all()))
    grid = torch.tensor([(e, f * N_FRAME) for e in range(8) for f in range(0, 256, 32)], device=DEV)
    t0 = time.time()
    model, _ = train(eeg, torch.tensor(Y, device=DEV), c, 0, start_frames=grid)
    print("parameters", sum(p.numel() for p in model.parameters()), "seconds per 100 steps", (time.time() - t0) / 4)
    p = predict(model, eeg, c)[(grid[:, 0] * N_CLIP + grid[:, 1] // N_FRAME).cpu().numpy()]
    s = scores(p, Y.reshape(-1, N_FRAME, c["dim"])[(grid[:, 0] * N_CLIP + grid[:, 1] // N_FRAME).cpu().numpy()], "mean")
    print("memorised clips ranked first:", float((s.argmax(1) == np.arange(64)).mean()))
    t0 = time.time()
    train(eeg, torch.tensor(Y, device=DEV), {**DEFAULT, "steps": 200}, 0)
    print("default batch: seconds per 100 steps", (time.time() - t0) / 2, "peak GPU GB", torch.cuda.max_memory_allocated() / 1e9)


if __name__ == "__main__":
    torch.backends.cudnn.benchmark = True
    frames = load_frames(TRAIN_EP)
    if sys.argv[1] == "sanity":
        sanity(frames)
        sys.exit()
    out = Path(sys.argv[3])
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["name"] for l in open(out)} if out.exists() else set()
    for extra in json.load(open(sys.argv[2])):
        if extra["name"] in done:
            continue
        over = {k: v for k, v in extra.items() if k not in ("name", "seeds")}
        assert not set(over) - set(DEFAULT), set(over) - set(DEFAULT)
        c, t0 = {**DEFAULT, **over}, time.time()
        rows = average(run_cv(c, frames, extra.get("seeds", [0])))
        with open(out, "a") as f:
            f.write(json.dumps({"name": extra["name"], "config": c, "seeds": extra.get("seeds", [0]), "rows": rows}) + "\n")
        print(f"\n### {extra['name']} {over} ({time.time() - t0:.0f} s)")
        for r in rows:
            print(show(r))
        sys.stdout.flush()
