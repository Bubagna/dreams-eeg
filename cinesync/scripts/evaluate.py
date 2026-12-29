"""Score the generated videos against the true clips. Usage: evaluate.py configs/plan.json"""
import json, sys, os, math
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np, torch, pandas as pd
from skimage.color import rgb2lab
from skimage.metrics import structural_similarity
from targets import ROOT, CLIPS, Siglip, read
from transformers import AutoModel, AutoModelForImageClassification, VideoMAEForVideoClassification
plan = json.load(open(ROOT / sys.argv[1])); run = ROOT / "runs" / plan["name"]
done = {p["id"] for p in plan["items"] if (run / f"{p['id']}.npz").exists()}
want = {}; [want.setdefault(p["clip"], []).append(p["id"]) for p in plan["items"]]
items = [p for p in plan["items"] if all(x in done for x in want[p["clip"]])]; print(len({p["clip"] for p in items}), "complete clips,", len(items), "videos")
IM = [torch.tensor(v).cuda().view(1, 3, 1, 1) for v in ([.485, .456, .406], [.229, .224, .225])]
def crop(v, s, m, sd):
    x = torch.from_numpy(np.ascontiguousarray(v)).cuda().permute(0, 3, 1, 2).float() / 255
    return (torch.nn.functional.interpolate(x, (s, s), mode="bicubic", antialias=True, align_corners=False).clamp(0, 1) - m) / sd
sig = Siglip(); dino = AutoModel.from_pretrained("facebook/dinov2-base").cuda().eval()
vit = AutoModelForImageClassification.from_pretrained("google/vit-base-patch16-224").cuda().eval()
vmae = VideoMAEForVideoClassification.from_pretrained("MCG-NJU/videomae-base-finetuned-kinetics").cuda().eval()
u = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True)
@torch.no_grad()
def feats(v):
    f16 = np.linspace(0, 32, 16).round().astype(int)
    return dict(sig=sig(v).mean(0), dino=dino(crop(v[::2], 224, *IM)).pooler_output.mean(0).cpu().numpy(),
                vit=vit(crop(v[::4], 224, .5, .5)).logits.softmax(-1).cpu().numpy(),
                vmae=vmae(crop(v[f16], 224, *IM)[None]).logits.softmax(-1).cpu().numpy(), lab=rgb2lab(v[::8, ::4, ::4]).reshape(-1, 3).mean(0))
def nway(g, p, n):
    """Exact expected n-way top-1 accuracy: the class is the top-1 class of the true clip, the n-1 distractors are random classes."""
    out = []
    for a, b in zip(g, p):
        c = a.argmax(); out.append(math.comb(int((b < b[c]).sum()), n - 1) / math.comb(len(b) - 1, n - 1))
    return float(np.mean(out))
cache = ROOT / "data/true_test_feats.npz"
if not cache.exists():
    r = [feats(read(CLIPS / f"{k:06d}.mp4")) for k in range(7560, 8100)]
    np.savez(cache, **{k: np.stack([x[k] for x in r]) for k in r[0]})
G = dict(np.load(cache)); P, rows = {k: [] for k in G}, []
for p in items:
    v, t, i = read(run / f"{p['id']}.mp4"), read(CLIPS / f"{p['clip']:06d}.mp4"), p["clip"] - 7560
    f = feats(v); [P[k].append(f[k]) for k in P]
    mse = np.maximum(((v[::4].astype(float) - t[::4]) ** 2).mean((1, 2, 3)), 1e-3)
    rows.append(dict(clip=p["clip"], cond=p["cond"], ssim=np.mean([structural_similarity(a, b, channel_axis=-1, data_range=255) for a, b in zip(v[::4], t[::4])]), psnr=np.mean(10 * np.log10(255 ** 2 / mse)),
                     img2=nway(G["vit"][i], f["vit"], 2), img50=nway(G["vit"][i], f["vit"], 50), vid2=nway(G["vmae"][i], f["vmae"], 2), vid50=nway(G["vmae"][i], f["vmae"], 50),
                     L=f["lab"][0], a=f["lab"][1], b=f["lab"][2], Lt=G["lab"][i][0], at=G["lab"][i][1], bt=G["lab"][i][2], dE=np.linalg.norm(f["lab"] - G["lab"][i])))
R = pd.DataFrame(rows); i = R["clip"].values - 7560
for k in ("sig", "dino"):
    g, p = u(G[k]), u(np.stack(P[k])); S = u(p - p.mean(0)) @ u(g - g.mean(0)).T; own = S[np.arange(len(S)), i]  # both sides centred, conditions pooled
    same = (np.arange(540)[None] // 270) == (i[:, None] // 270)
    R[f"{k}_rank"] = (S < own[:, None]).sum(1) / 539; R[f"{k}_rank_ep"] = ((S < own[:, None]) & same).sum(1) / 269; R[f"{k}_cos"] = own
R.to_csv(run / "scores.csv", index=False); np.savez(run / "features.npz", **{k: np.stack(v) for k, v in P.items()}); print(R.groupby("cond").mean().T.round(3))
