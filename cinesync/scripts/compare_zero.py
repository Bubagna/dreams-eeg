"""Pixel and latent distance of A from B (other EEG), Z (EEG zero) and C (other fMRI), same clip and same noise."""
import json
import numpy as np
from targets import ROOT, read
R = ROOT / "runs"; clips = sorted(p["clip"] for p in json.load(open(ROOT / "configs/zero4.json"))["items"])
P = lambda c, k: R / ("zero4" if k == "Z" else "main24") / f"{c:06d}_{k}"
for a, b in (("A", "B"), ("A", "Z"), ("B", "Z"), ("A", "C")):
    o = []
    for c in clips:
        x, y = (read(f"{P(c, k)}.mp4").astype(float) for k in (a, b)); u, v = (np.load(f"{P(c, k)}.npz")["z"].astype(float) for k in (a, b))
        o.append((np.abs(x - y).mean(), np.linalg.norm(u - v) / np.linalg.norm(u)))
    o = np.array(o); print(f"{a}-{b} pixels {np.round(o[:, 0], 1).tolist()} mean {o[:, 0].mean():.1f} | latents {np.round(o[:, 1], 2).tolist()} mean {o[:, 1].mean():.2f}")
