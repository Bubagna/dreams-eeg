"""Feasibility: load, generate training clips, time, memory, determinism."""
import sys, time
import numpy as np, torch, imageio
from cs_model import *
sub, fm, eg = sys.argv[1:4]
m, a = load(sub)
F, E = np.load(ROOT / fm, mmap_mode="r"), np.load(ROOT / eg, mmap_mode="r")
(ROOT / "tmp").mkdir(exist_ok=True)
for j, i in enumerate([4000, 4000, 1000]):
    s = slice(5 * i, 5 * i + 5); c, uc = condition(m, F[s], E[s])
    print({k: (v.shape, v.dtype) for k, v in c.items()}, "uc zero", bool((uc["crossattn"] == 0).all()))
    t = time.time(); v, z = generate(m, c, uc, 42); print(f"clip {i} seconds {time.time()-t:.1f} peak GPU GB {torch.cuda.max_memory_allocated()/1e9:.1f}", v.shape, "latent finite", np.isfinite(z).all(), flush=True)
    if j == 1: print("deterministic", np.array_equal(z, zp))
    zp = z; imageio.mimwrite(ROOT / f"tmp/smoke_{sub}_{i}.mp4", v, fps=8)
