"""Stimulus embeddings from the CC0 metadata only (the videos are not available here).

Usage: targets.py OUT_DIR
semantic: mean of the unit SigLIP 2 text embeddings of 5 human descriptions and 5 GIT captions of the middle frame.
human / frame: the two halves separately. mpnet: all-mpnet-base-v2 on the human descriptions. motion: change of the motion energy during the video.
"""
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import torch
from transformers import AutoModel, AutoProcessor, AutoTokenizer

META = Path("/srv/projects/DREAMS/data/EEGMoments/stimuli_metadata")
SIGLIP, SIGLIP_REV = "google/siglip2-so400m-patch14-384", "e8e487298228002f3d8a82e0cd5c8ea9c567f57f"
MPNET = "sentence-transformers/all-mpnet-base-v2"
out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
ann, git = json.load(open(META / "annotations.json")), json.load(open(META / "llm_frame_annotations.json"))
ids = [f"{i:04d}" for i in range(1, 1103)]
assert list(ann) == ids and list(git) == ids and all((ann[i]["set"] == "test") == (int(i) > 1000) for i in ids)
human = [[t.strip().lower() for t in ann[i]["text_descriptions"]] for i in ids]
frame = [[t.strip().lower() for t in git[i]["GIT-git-large-coco"]] for i in ids]
assert all(len(h) == len(f) == 5 for h, f in zip(human, frame))
unit = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True)

proc = AutoProcessor.from_pretrained(SIGLIP, revision=SIGLIP_REV)
model = AutoModel.from_pretrained(SIGLIP, revision=SIGLIP_REV, dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()


@torch.inference_mode()
def siglip(texts):
    res = []
    for a in range(0, len(texts), 128):
        tok = proc.tokenizer(texts[a:a + 128], padding="max_length", truncation=True, max_length=64, return_tensors="pt")
        y = model.get_text_features(input_ids=tok["input_ids"].cuda())
        res.append((y if torch.is_tensor(y) else y.pooler_output).float().cpu())
    return unit(torch.cat(res).numpy()).reshape(1102, 5, -1)


h, f = siglip(sum(human, [])), siglip(sum(frame, []))
np.save(out / "semantic.npy", unit(np.concatenate([h, f], 1).mean(1)).astype(np.float32))
np.save(out / "human_each.npy", h.astype(np.float32))
np.save(out / "human.npy", unit(h.mean(1)).astype(np.float32))
np.save(out / "frame.npy", unit(f.mean(1)).astype(np.float32))
del model

tok, model = AutoTokenizer.from_pretrained(MPNET), AutoModel.from_pretrained(MPNET, use_safetensors=True).cuda().eval()
with torch.inference_mode():
    res = []
    flat = [t.strip() for i in ids for t in ann[i]["text_descriptions"]]
    for a in range(0, len(flat), 128):
        b = tok(flat[a:a + 128], padding=True, truncation=True, max_length=384, return_tensors="pt").to("cuda")
        y, m = model(**b).last_hidden_state, b["attention_mask"][..., None]
        res.append(((y * m).sum(1) / m.sum(1)).float().cpu())
mp = unit(torch.cat(res).numpy()).reshape(1102, 5, -1)
np.save(out / "mpnet.npy", unit(mp.mean(1)).astype(np.float32))

# Motion energy: 6555 filters x 3 bins of 1 s, published already z-scored over the 3 bins of each video. The absolute energy is therefore lost
# and only its change during the video is left; all values are kept as one vector.
me = []
for i in ids:
    with h5py.File(META / f"ME_feats_matlab/vid_idx{i}_ME_fps-orig.mat", "r") as g:
        me.append(g["S_fin"][:])
print("motion energy shapes", {m.shape for m in me}, "non-finite", sum(int((~np.isfinite(m)).sum()) for m in me))
me = np.nan_to_num(np.stack(me))
print("largest |mean over the 3 bins|", np.abs(me.mean(-1)).max(), "sd over the bins, quantiles", np.percentile(me.std(-1, ddof=1), [0, 5, 50, 95, 100]))
np.save(out / "motion.npy", me.reshape(1102, -1).astype(np.float32))
s = np.load(out / "semantic.npy")
c = s[1000:] @ s[1000:].T
print("semantic, similarity between test videos: mean", c[~np.eye(102, dtype=bool)].mean(), "max", c[~np.eye(102, dtype=bool)].max())
print({p.name: np.load(p).shape for p in out.glob("*.npy")}, "(mpnet revision: see refs/main in the Hugging Face cache)")
