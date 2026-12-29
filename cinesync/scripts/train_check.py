"""Training clips: contact sheet (true above generated) and rank of the true clip inside its episode, SigLIP 2, centred on the episode."""
import json
import numpy as np
from PIL import Image
from targets import ROOT, CLIPS, Siglip, read
u = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True); f = Siglip(); rows = []
V = [(p["clip"], ROOT / f"runs/train3/{p['id']}.mp4") for p in json.load(open(ROOT / "configs/train3.json"))["items"]] + [(6700, ROOT / "tmp/smoke_05_4000.mp4")]
for c, p in V:
    e = c // 270 * 270; G = np.stack([f(read(CLIPS / f"{k:06d}.mp4")[::4]).mean(0) for k in range(e, e + 270)]); g = read(p); q = f(g[::4]).mean(0)
    S = u(G - G.mean(0)) @ u(q - G.mean(0)); print(f"clip {c}: rank inside the episode {(S < S[c - e]).sum() / 269:.3f} (chance 0.5), cosine {S[c - e]:.3f}", flush=True)
    for v in (read(CLIPS / f"{c:06d}.mp4"), g): rows.append(np.concatenate([np.asarray(Image.fromarray(v[i]).resize((300, 200))) for i in (0, 10, 21, 32)], 1))
Image.fromarray(np.concatenate(rows)).save(ROOT / "runs/train3/sheet.png")
