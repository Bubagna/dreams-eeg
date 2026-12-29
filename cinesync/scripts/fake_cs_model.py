"""Stand-in for cs_model, to test cond_analysis.py on the CPU without the weights: random linear encoders with the same interface (8 tokens)."""
import sys, types
from pathlib import Path
import numpy as np, torch
ROOT = Path.home() / "dreams/cinesync"; WEIGHTS = Path("/nonexistent"); N = 8
torch.Tensor.cuda = lambda s, *a, **k: s
class Enc(torch.nn.Module):
    def __init__(s, d, k): super().__init__(); s.w = torch.nn.Linear(d, 2048); s.k = k
    def forward(s, x):
        x = x.reshape(len(x), 5, -1)[:, :, :: s.k][:, :, : s.w.in_features]; y = s.w(x); return y[:, 0, :16], torch.cat([y, y], 1)[:, :N]
class Emb(torch.nn.Module):
    def __init__(s): super().__init__(); s.fmri_encoder = Enc(300, 60); s.eeg_encoder = Enc(300, 170); s.fmri_eeg_linear = torch.nn.Linear(4096, 4096)
def load(sub):
    m = types.SimpleNamespace(conditioner=types.SimpleNamespace(embedders=[Emb().bfloat16()]), model=None, first_stage_model=None)
    orig = torch.load
    def fake(f, *a, **k): return {"module": {"conditioner.embedders.0." + n: v for n, v in m.conditioner.embedders[0].state_dict().items()}} if "nonexistent" in str(f) else orig(f, *a, **k)
    torch.load = fake; return m, None
