"""Condition means and paired contrasts, with block bootstrap intervals and block sign-flip tests. Usage: stats.py run_name"""
import sys
import numpy as np, pandas as pd
from pathlib import Path
R = pd.read_csv(Path.home() / "dreams/cinesync/runs" / sys.argv[1] / "scores.csv"); g = np.random.default_rng(0); run = Path.home() / "dreams/cinesync/runs" / sys.argv[1]; C = sorted(R.cond.unique())
n = R["clip"].nunique(); step = 540 / n; L = max(1, round(24 / step)); print(f"{n} clips, one every {step:.1f}; blocks of {L} sampled clips (about 96 s)")
def ci(x):
    s = (g.integers(0, len(x), (10000, int(np.ceil(len(x) / L))))[:, :, None] + np.arange(L)) % len(x); return np.quantile(x[s.reshape(10000, -1)].mean(1), [.025, .975])
def p_flip(x):
    b = np.arange(len(x)) // L; s = g.choice([-1, 1], (20000, b.max() + 1))[:, b]; return ((np.abs((s * x).mean(1)) >= abs(x.mean()) - 1e-12).sum() + 1) / 20001
for m in ["sig_rank", "sig_rank_ep", "dino_rank", "dino_rank_ep", "sig_cos", "ssim", "psnr", "img2", "img50", "vid2", "vid50", "dE"]:
    T = R.pivot(index="clip", columns="cond", values=m).sort_index(); print(f"\n{m}")
    for c in C: v = T[c].dropna().values; q = ci(v); print(f"  {c} n {len(v)}: {v.mean():.3f} [{q[0]:.3f}, {q[1]:.3f}]")
    if "rank" in m:
        x = T["A"].dropna().values - 0.5; q = ci(x); print(f"  A against chance (0.5), n {len(x)}: {x.mean():+.4f} [{q[0]:+.4f}, {q[1]:+.4f}] p {p_flip(x):.4f}; detectable with 80 % power about {2.8 * (q[1] - q[0]) / 3.92:.4f}")
    for a, b, w in (("A", "C", "fMRI, right EEG: positive control"), ("A", "B", "EEG, right fMRI"), ("C", "D", "EEG, wrong fMRI"), ("A", "D", "both")):
        if a in C and b in C:
            x = (T[a] - T[b]).dropna().values; q = ci(x); print(f"  {a}-{b} ({w}, n {len(x)}): {x.mean():+.4f} [{q[0]:+.4f}, {q[1]:+.4f}] p {p_flip(x):.4f}; detectable with 80 % power about {2.8 * (q[1] - q[0]) / 3.92:.4f}")
print("\ncorrelation across clips between generated and true mean colour (Lab)")
for c in C: q = R[(R.cond == c) & R["clip"].isin(R[R.cond == "A"]["clip"])]; print(f"  {c} n {len(q)}", {k: round(np.corrcoef(q[k], q[k + "t"])[0, 1], 3) for k in ("L", "a", "b")})
print("\nhow different are two videos of the same clip (same noise)? mean absolute pixel difference, 0-255, and relative latent difference")
from targets import read
for a, b in (("A", "B"), ("C", "D"), ("A", "C")):
    o = []
    for c in sorted(R[R.cond == "B"]["clip"].unique()):
        u, v = (read(run / f"{c:06d}_{k}.mp4").astype(float) for k in (a, b)); x, y = (np.load(run / f"{c:06d}_{k}.npz")["z"].astype(float) for k in (a, b))
        o.append((int(c), round(np.abs(u - v).mean(), 2), round(np.linalg.norm(x - y) / np.linalg.norm(x), 3)))
    print(f"  {a}-{b}", o)
