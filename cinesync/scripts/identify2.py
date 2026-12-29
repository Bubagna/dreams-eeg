"""Clip identification with a ridge fitted on training episodes. Usage: identify2.py raw | tokens"""
import sys
from pathlib import Path
import numpy as np
ROOT = Path.home() / "dreams/cinesync"
U = np.load("/srv/projects/DREAMS/data/processed/cinebrain_sub01/siglip2/clip_embeddings.npy")  # clips 0-5399
d = np.load(ROOT / "data/siglip_test.npz"); fr = {int(c): f for c, f in zip(d["clips"], d["frames"])}
norm = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True)
Y11 = norm(np.stack([fr[k][2:31:4].mean(0) for k in range(7560, 8100)]))
test = np.arange(4860, 5400); ep = test // 270
print("same clip, two pipelines, cosine", round(float((norm(np.stack([fr[k][2:31:4].mean(0) for k in range(4860, 5400)])) * U[4860:]).sum(1).mean()), 4))


def ranks(P, Y):
    P = P.copy(); Y = Y.copy(); r = np.zeros(len(P))
    for e in np.unique(ep):
        c = np.where(ep == e)[0]; p, y = norm(P[c] - P[c].mean(0)), norm(Y[c] - Y[c].mean(0)); S = p @ y.T; r[c] = (S < np.diag(S)[:, None]).sum(1) / (len(c) - 1)
    return r


def boot(r, L=15, n=4000):
    g = np.random.default_rng(0); idx = [np.where(ep == e)[0] for e in np.unique(ep)]
    M = [r[np.concatenate([i[(g.integers(0, len(i), len(i) // L)[:, None] + np.arange(L)) % len(i)].ravel() for i in idx])].mean() for _ in range(n)]
    return f"{r.mean():.3f} [{np.quantile(M, .025):.3f}, {np.quantile(M, .975):.3f}]"


def ridge(Xa, Ya, Xb, a=0.1):
    """Linear kernel ridge; every column centred with the mean of its own set, as the episodes have different offsets."""
    Xa, Xb = Xa - Xa.mean(0), Xb - Xb.mean(0); K = Xa @ Xa.T
    return (Xb @ Xa.T) @ np.linalg.solve(K + a * np.trace(K) / len(K) * np.eye(len(K), dtype=K.dtype), Ya - Ya.mean(0))


if sys.argv[1] == "raw":
    F = np.asarray(np.load(ROOT / "data/fmri_file_sub0001.npy", mmap_mode="r")).reshape(20, 1350, -1); F = (F - F.mean(1, keepdims=True)) / (F.std(1, keepdims=True) + 1e-6); F = F.reshape(27000, -1)
    clipmean = lambda ks, o: np.stack([F[np.clip(np.arange(5 * k + o, 5 * k + 5 + o), k // 270 * 1350, k // 270 * 1350 + 1349)].mean(0) for k in ks])
    for o in (-20, -10, -5, -3, 0, 3, 5, 10, 20): print(f"raw fMRI subject 5, segments shifted by {o:+d}: {boot(ranks(ridge(clipmean(range(2700), o), U[:2700], clipmean(test, o)), Y11))}", flush=True)
else:
    import torch
    from cs_model import load, WEIGHTS
    m, _ = load("05"); del m.model, m.first_stage_model; torch.cuda.empty_cache(); emb = m.conditioner.embedders[0]
    @torch.no_grad()
    def tokens(net, A, ks, scale=1.0, z=False):
        out = []
        for a in range(0, len(ks), 20):
            x = torch.from_numpy(np.stack([np.asarray(A[5 * k: 5 * k + 5]) for k in ks[a:a + 20]])).cuda() * scale
            if z: x = x.transpose(1, 2).flatten(2); x = ((x - x.mean(-1, keepdim=True)) / (x.std(-1, keepdim=True) + 1e-12)).clamp(-5, 5).unflatten(2, (5, 800)).transpose(1, 2).contiguous()
            out.append(net(x.to(torch.bfloat16))[1].float().flatten(1).cpu().numpy())
        return np.concatenate(out)
    F = np.load(ROOT / "data/fmri_file_sub0001.npy", mmap_mode="r"); E = np.load(ROOT / "data/eeg_sub0001.npy", mmap_mode="r")
    print("fMRI tokens, subject 5 model:", boot(ranks(ridge(tokens(emb.fmri_encoder, F, range(2700)), U[:2700], tokens(emb.fmri_encoder, F, test)), Y11)), flush=True)
    P0 = "conditioner.embedders.0."; sd = torch.load(WEIGHTS / "subject-01/1/mp_rank_00_model_states.pt", map_location="cpu", mmap=True, weights_only=True)["module"]
    print(emb.load_state_dict({k[len(P0):]: v for k, v in sd.items() if k.startswith(P0)}, strict=True))
    for lab, kw in {"as released": {}, "x1e4": dict(scale=1e4), "x1e6 (uV)": dict(scale=1e6), "z-score": dict(z=True)}.items():
        print(f"EEG tokens, subject 1 model, {lab}:", boot(ranks(ridge(tokens(emb.eeg_encoder, E, range(2700, 4860), **kw), U[2700:4860], tokens(emb.eeg_encoder, E, test, **kw)), U[4860:5400])), flush=True)
