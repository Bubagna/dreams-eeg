"""Fix clips, donors and seeds before any video is generated. Usage: make_plan.py n_clips name [n_quartets]
With n_quartets, only that many clips, evenly spread, get all four conditions; the others get A and C. Quartets are spaced evenly in the running order."""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path.home() / "dreams/cinesync"
n, name = int(sys.argv[1]), sys.argv[2]
d = np.load(ROOT / "data/siglip_test.npz"); fr = d["frames"]; row = {int(c): i for i, c in enumerate(d["clips"])}
clip_of = lambda k: k + 2700  # subject 5: runs 11-20 are season 11, clips 5400-8099
M = np.stack([fr[row[clip_of(k)]].mean(0) for k in range(4860, 5400)]); M /= np.linalg.norm(M, axis=1, keepdims=True); S = M @ M.T
g = np.random.default_rng(20261222)
lim = np.quantile(S[np.triu_indices(540, 1)], 0.75)  # donors must not look like the target
pos = lambda i: i % 270
def donors(i):
    """Two clips of the OTHER test episode, at a similar position (within 12 clips = 48 s), at least 5 clips apart."""
    o = (1 - i // 270) * 270
    c = [j for j in range(o, o + 270) if abs(pos(j) - pos(i)) <= 12 and S[i, j] < lim]
    p = [(a, b) for a in c for b in c if abs(a - b) >= 5]
    return p[g.integers(len(p))] if p else None
clips = []
for i in np.linspace(2, 537, n).round().astype(int):
    for k in [x for s in range(8) for x in (i + s, i - s)]:
        q = donors(k) if 0 <= k < 540 and k not in [c[0] for c in clips] else None
        if q: clips.append((int(k), q)); break
order = g.permutation(len(clips)); items = []; full = set(range(len(clips)))
if len(sys.argv) > 3:
    q = int(sys.argv[3]); by_time = np.argsort([c[0] for c in clips]); full = {int(by_time[int((j + 0.5) * len(clips) / q)]) for j in range(q)}
    a, b = [int(r) for r in order if r in full], [int(r) for r in order if r not in full]; order = []; m = len(b) // len(a)
    for j, r in enumerate(a): order += [r] + (b[j * m:(j + 1) * m] if j < len(a) - 1 else b[j * m:])
for r in order:
    i, (f, e) = clips[r]; t = 4860
    for cond, (a, b) in dict(A=(i, i), C=(f, i), B=(i, e), D=(f, e)).items():
        if cond in "BD" and r not in full: continue
        items.append(dict(id=f"{clip_of(t + i):06d}_{cond}", clip=clip_of(t + i), cond=cond, f=int(t + a), e=int(t + b), seed=int(1000 + i)))
json.dump(dict(name=name, subject="05", fmri="data/fmri_file_sub0001.npy", eeg="data/eeg_sub0005.npy", similarity_limit=float(lim), items=items), open(ROOT / f"configs/{name}.json", "w"), indent=1)
print(len(clips), "clips", len(items), "videos; donor similarity limit", round(float(lim), 3))
print("mean similarity target-fMRI donor", np.mean([S[i, f] for i, (f, e) in clips]), "target-EEG donor", np.mean([S[i, e] for i, (f, e) in clips]))
