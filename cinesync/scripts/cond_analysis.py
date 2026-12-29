"""Conditioner only (no video): how much do its outputs depend on the EEG and on the fMRI, and do they identify the clip?"""
import sys, json
import numpy as np, torch
from cs_model import *
sub = sys.argv[1]
F = np.load(ROOT / "data/fmri_file_sub0001.npy", mmap_mode="r"); E = np.load(ROOT / f"data/eeg_sub00{sub}.npy", mmap_mode="r")
clip_of = lambda k: np.where(k < 2700, k, k + 2700) if sub == "05" else k
m, _ = load(sub)
del m.model, m.first_stage_model; torch.cuda.empty_cache()
emb = m.conditioner.embedders[0]
T = {}
for n in ("test", "train"):
    d = np.load(ROOT / f"data/siglip_{n}.npz"); T.update(zip(d["clips"].tolist(), d["frames"]))
seg = lambda A, k, o=0: np.asarray(A[5 * k + o: 5 * k + 5 + o])


@torch.no_grad()
def run(fi, ei, dt=torch.bfloat16, eeg_scale=1.0, eeg_z=False, off=0):
    """Return fMRI class token, EEG class token, conditioner output for lists of clip indices."""
    out = [[], [], []]
    for a in range(0, len(fi), 20):
        f = torch.from_numpy(np.stack([seg(F, k, off) for k in fi[a:a + 20]])).cuda()
        e = torch.from_numpy(np.stack([seg(E, k) for k in ei[a:a + 20]])).cuda() * eeg_scale
        if eeg_z:
            e = e.transpose(1, 2).flatten(2); e = ((e - e.mean(-1, keepdim=True)) / (e.std(-1, keepdim=True) + 1e-12)).clamp(-5, 5).unflatten(2, (5, 800)).transpose(1, 2).contiguous()
        fc, fx = emb.fmri_encoder(f.to(dt)); ec, ex = emb.eeg_encoder(e.to(dt))
        for o, x in zip(out, (fc, ec, emb.fmri_eeg_linear(torch.cat([fx, ex], -1)))): o.append(x.float().cpu())
    return [torch.cat(o) for o in out]


def target(ks):
    return {"mean frame": np.stack([T[int(clip_of(np.array(k)))].mean(0) for k in ks])}


def ranks(P, Y, ep):
    """Rank of the true clip (1 = best, 0.5 = chance) among clips of the same episode; columns centred within the set."""
    P = P - P.mean(0); Y = Y - Y.mean(0)
    P = P / (np.linalg.norm(P, axis=1, keepdims=True) + 1e-12); Y = Y / np.linalg.norm(Y, axis=1, keepdims=True); S = P @ Y.T
    r = np.zeros(len(S))
    for i in range(len(S)):
        c = np.where(ep == ep[i])[0]; c = c[c != i]; r[i] = (S[i, i] > S[i, c]).mean() + 0.5 * (S[i, i] == S[i, c]).mean()
    return r


def boot(r, ep, L=15, n=2000):
    """Mean with a 95 % interval from a circular block bootstrap (blocks of 15 clips = 1 min) inside each episode."""
    g = np.random.default_rng(0); idx = [np.where(ep == e)[0] for e in np.unique(ep)]; M = []
    for _ in range(n):
        s = np.concatenate([i[(g.integers(0, len(i), len(i) // L)[:, None] + np.arange(L)) % len(i)].ravel() for i in idx]); M.append(r[s].mean())
    return f"{r.mean():.3f} [{np.quantile(M, .025):.3f}, {np.quantile(M, .975):.3f}]"


test = np.arange(4860, 5400); ep = test // 270
# The class-token heads (cls_proj, v_clip_linear) still hold their random initialisation in the release, so class tokens are not scored against SigLIP.
don = np.concatenate([test[270:], test[:270]])  # same position, other test episode
if "identify" not in sys.argv:  # this part finished in job 952
    print("== TEST: how much the conditioner output changes when one signal is swapped")
    for dt, lab in ((torch.bfloat16, "bfloat16 (as released)"), (torch.float32, "float32")):
        emb.to(dt)
        A, B, C, D, Z = (run(f, e, dt)[2] for f, e in ((test, test), (test, don), (don, test), (don, np.roll(don, 20)), (test, test)))
        zero = run(test, test, dt, eeg_scale=0.0)[2]
        between = (A - A.mean(0)).pow(2).sum((1, 2)).sqrt()
        for n, X, Y in (("same input twice", A, Z), ("EEG swapped (A vs B)", A, B), ("EEG replaced by zeros", A, zero), ("fMRI swapped (A vs C)", A, C), ("EEG swapped, wrong fMRI (C vs D)", C, D)):
            d = (X - Y).pow(2).sum((1, 2)).sqrt()
            print(f"  {lab} | {n}: bit-identical clips {(X == Y).all(2).all(1).sum().item()}/540, elements equal {(X == Y).float().mean():.4f}, |change|/|output| {(d / X.pow(2).sum((1, 2)).sqrt()).mean():.3e}, |change|/spread between clips {(d / between).mean():.3e}")
        if dt == torch.bfloat16: np.savez(ROOT / f"data/cond_{sub}.npz", **{k: v.flatten(1).half().numpy() for k, v in dict(A=A, B=B, C=C, D=D).items()})
    emb.bfloat16()
if "identify" not in sys.argv:  # finished in job 960
    print("== SECONDARY: same swap with the EEG in other units (not what the released code does)")
    for lab, kw in {"x1e3": dict(eeg_scale=1e3), "x1e4": dict(eeg_scale=1e4), "x1e5": dict(eeg_scale=1e5), "x1e6 (uV)": dict(eeg_scale=1e6), "z-score": dict(eeg_z=True)}.items():
        X, Y = run(test, test, **kw)[2], run(test, don, **kw)[2]; d = (X - Y).pow(2).sum((1, 2)).sqrt(); dA = (X - run(test, test)[2]).pow(2).sum((1, 2)).sqrt()
        print(f"  EEG {lab}: |change when swapped|/|output| {(d / X.pow(2).sum((1, 2)).sqrt()).mean():.3e}; |distance from the output as released|/|output| {(dA / X.pow(2).sum((1, 2)).sqrt()).mean():.3e}")
print("== TEST: identify the clip from the conditioner output (kernel ridge fitted on one test episode, tested on the other)")
Y = target(test)["mean frame"]
def krr(X):
    X = X.flatten(1).numpy(); r = np.zeros(540)
    for te in (0, 1):
        a, b = np.where(ep - 18 != te)[0], np.where(ep - 18 == te)[0]
        Xa, Xb = X[a] - X[a].mean(0), X[b] - X[b].mean(0); K = Xa @ Xa.T; K2 = Xb @ Xa.T
        P = K2 @ np.linalg.solve(K + 0.1 * np.trace(K) / len(a) * np.eye(len(a)), Y[a] - Y[a].mean(0)); r[b] = ranks(P, Y[b], ep[b])
    return r
emb.bfloat16(); A, B, C, D = (run(f, e)[2] for f, e in ((test, test), (test, don), (don, test), (don, np.roll(don, 20))))
rr = {n: krr(X) for n, X in dict(A=A, B=B, C=C, D=D).items()}
@torch.no_grad()
def eeg_tokens(kw):
    keep = emb.fmri_eeg_linear; emb.fmri_eeg_linear = torch.nn.Identity()
    x = run(test, test, **kw)[2][:, :, 2048:].clone(); emb.fmri_eeg_linear = keep; return x
for lab, kw in {"EEG tokens as released": {}, "EEG tokens, float32": dict(dt=torch.float32), "EEG tokens x1e4": dict(eeg_scale=1e4), "EEG tokens x1e6 (uV)": dict(eeg_scale=1e6), "EEG tokens z-score": dict(eeg_z=True)}.items():
    emb.to(kw.get("dt", torch.bfloat16)); rr[lab] = krr(eeg_tokens(kw)); emb.bfloat16(); print(f"  {lab}: {boot(rr[lab], ep)}", flush=True)
keep = emb.fmri_eeg_linear; emb.fmri_eeg_linear = torch.nn.Identity(); rr["fMRI tokens"] = krr(run(test, test)[2][:, :, :2048].clone())
for o in (-5, 5):
    q = np.clip(test, 4862, 5397); rr[f"fMRI tokens, segments shifted by {o}"] = krr(run(q, q, off=o)[2][:, :, :2048].clone())
emb.fmri_eeg_linear = keep
pos = np.concatenate([np.stack([np.sin(2 * np.pi * h * np.arange(270) / 540) for h in range(1, 6)] + [np.cos(2 * np.pi * h * np.arange(270) / 540) for h in range(1, 6)], 1)] * 2)
rr["position only"] = krr(torch.from_numpy(pos)[:, None])
for n, r in rr.items(): print(f"  {n}: {boot(r, ep)}")
print(f"  A - B: {boot(rr['A'] - rr['B'], ep)}   A - C: {boot(rr['A'] - rr['C'], ep)}   C - D: {boot(rr['C'] - rr['D'], ep)}")

# Added on 23 Dec 2026, 00:10: the released EEG of subject 5 has jumps at the 0.8 s segment borders, so it may not match the clips.
# Same questions with the weights AND the EEG of subject 1, whose released EEG is continuous. The fMRI file is not subject 1's, which does not matter for the EEG swap.
if sub == "05":
    print("== SUBJECT 1: weights and EEG of subject 1 (continuous EEG)")
    sd = torch.load(WEIGHTS / "subject-01/1/mp_rank_00_model_states.pt", map_location="cpu", mmap=True, weights_only=True)["module"]
    P0 = "conditioner.embedders.0."; print("  load:", emb.load_state_dict({k[len(P0):]: v for k, v in sd.items() if k.startswith(P0)}, strict=True))
    E = np.load(ROOT / "data/eeg_sub0001.npy", mmap_mode="r"); clip_of = lambda k: k; Y = target(test)["mean frame"]
    for dt, lab in ((torch.bfloat16, "bfloat16 (as released)"), (torch.float32, "float32")):
        emb.to(dt); A, B, Z, C = run(test, test, dt)[2], run(test, don, dt)[2], run(test, test, dt, eeg_scale=0.0)[2], run(don, test, dt)[2]; q = A.pow(2).sum((1, 2)).sqrt()
        for n, X in (("EEG swapped", B), ("EEG replaced by zeros", Z), ("fMRI swapped", C)): print(f"  {lab} | {n}: |change|/|output| {((A - X).pow(2).sum((1, 2)).sqrt() / q).mean():.3e}")
        del A, B, Z, C
    emb.bfloat16(); r1 = {}
    for lab, kw in {"EEG tokens as released": {}, "EEG tokens x1e4": dict(eeg_scale=1e4), "EEG tokens x1e6 (uV)": dict(eeg_scale=1e6), "EEG tokens z-score": dict(eeg_z=True)}.items():
        r1[lab] = krr(eeg_tokens(kw)); print(f"  identify the clip, {lab}: {boot(r1[lab], ep)}")
    print(f"  identify the clip, position only: {boot(krr(torch.from_numpy(pos)[:, None]), ep)}")
