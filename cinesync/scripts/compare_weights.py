"""Are the encoders of the two released subjects close to a common start, layer by layer? And does each input layer still follow PyTorch's random initialisation?
Default initialisation of Linear/Conv1d: uniform in +-1/sqrt(fan_in). A weight that never moved is still uniform with exactly that bound (up to bfloat16 rounding)."""
import re, collections
import numpy as np, torch
from scipy.stats import kstest
torch.serialization.add_safe_globals([np._core.multiarray._reconstruct, np.ndarray, np.dtype, type(np.dtype(np.uint32)), set])
W = "/srv/projects/DREAMS/data/CineSync/subject-{}/1/mp_rank_00_model_states.pt"
A, B = (torch.load(W.format(s), map_location="cpu", mmap=True, weights_only=True)["module"] for s in ("01", "05"))
P = "conditioner.embedders.0."; groups = collections.OrderedDict()
def row(k):
    a, b = A[k].float(), B[k].float(); d = (a - b).pow(2).mean().sqrt() / a.pow(2).mean().sqrt()
    fan = a[0].numel() if a.dim() > 1 else None; init = ""
    if fan and k.endswith("weight") and "norm" not in k:
        x = a.flatten()[torch.randperm(a.numel(), generator=torch.Generator().manual_seed(0))[:20000]].numpy(); lim = fan ** -0.5
        init = f"max/bound {a.abs().max().item() / lim:.3f}  distance from uniform (KS) {kstest(x, 'uniform', (-lim, 2 * lim)).statistic:.4f}"
    return (a == b).float().mean().item(), d.item(), init
print("EEG and fMRI encoders, subject 01 against subject 05")
for k in A:
    if not k.startswith(P) or "logit" in k: continue
    s, d, init = row(k); g = re.sub(r"(layers\.\d+)\..*", r"\1", k[len(P):])
    if "layers." in g: groups.setdefault(g, []).append((s, d, A[k].numel()))
    else: print(f"  {k[len(P):]:45s} identical {s:.4f}  relative difference {d:.2e}  {init}")
for g, v in groups.items():
    n = np.array([x[2] for x in v]); print(f"  {g:45s} identical {np.average([x[0] for x in v], weights=n):.4f}  mean relative difference {np.average([x[1] for x in v], weights=n):.2e}")
for k in ("eeg_encoder.encoder_layers.0.self_attn.q_proj.weight", "eeg_encoder.encoder_layers.11.feed_forward.fc1.weight", "fmri_encoder.transformer.layers.0.self_attn.q_proj.weight", "fmri_encoder.transformer.layers.11.feed_forward.fc1.weight"):
    print(f"  {k}: {row(P + k)[2]}")
for lab, f in (("frozen transformer base weights", lambda k: "diffusion_model" in k and "matrix_" not in k), ("LoRA", lambda k: "matrix_" in k)):
    v = [row(k)[:2] for k in list(filter(f, A))[::40]]; print(f"  {lab}: identical {np.mean([x[0] for x in v]):.4f}, relative difference {np.mean([x[1] for x in v]):.2e} ({len(v)} tensors)")
