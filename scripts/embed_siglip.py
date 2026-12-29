"""SigLIP 2 embeddings of the 5400 clips of subject 1: per frame, normalised mean per clip, and captions."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import av
import numpy as np
import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor

from common import CLIPS, N_CLIPS, OUT, RAW

MODEL = "google/siglip2-so400m-patch14-384"
MAX_TOKENS = 64

ap = argparse.ArgumentParser()
ap.add_argument("--revision", required=True)
ap.add_argument("--n", type=int, default=N_CLIPS)
ap.add_argument("--out", type=Path, default=OUT / "siglip2")
ap.add_argument("--frames", type=int, default=8)
ap.add_argument("--batch", type=int, default=32)
args = ap.parse_args()
args.out.mkdir(parents=True, exist_ok=True)

# 33 frames at 8 fps cover 4 s and the last one belongs to the next clip: take the centres of equal parts of the first 32
FRAMES = ((np.arange(args.frames) + 0.5) * 32 / args.frames).astype(int)


def pixels(i):
    with av.open(str(CLIPS / f"{i:06d}.mp4")) as c:
        frames = [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]
    return processor.image_processor([Image.fromarray(frames[k]) for k in FRAMES], return_tensors="pt")["pixel_values"]


def features(x):
    return (x if torch.is_tensor(x) else x.pooler_output).float()


processor = AutoProcessor.from_pretrained(MODEL, revision=args.revision)
model = AutoModel.from_pretrained(MODEL, revision=args.revision, dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()
captions = {int(Path(c["video"]).stem): c["text"] for c in json.load(open(RAW / "captions-qwen-2.5-vl-7b.json"))}
# SigLIP 2 was trained on lower-case text
texts = [captions[i].lower() for i in range(args.n)]

image, text = [], []
with torch.inference_mode(), ThreadPoolExecutor(8) as pool:
    for start in range(0, args.n, args.batch):
        px = torch.cat(list(pool.map(pixels, range(start, min(start + args.batch, args.n)))))
        image.append(features(model.get_image_features(pixel_values=px.cuda().to(torch.bfloat16))).cpu())
        if start % (args.batch * 20) == 0:
            print(start, flush=True)
    for start in range(0, args.n, 128):
        tok = processor.tokenizer(texts[start:start + 128], padding="max_length", truncation=True, max_length=MAX_TOKENS, return_tensors="pt")
        text.append(features(model.get_text_features(input_ids=tok["input_ids"].cuda())).cpu())

frames = torch.nn.functional.normalize(torch.cat(image), dim=-1).reshape(args.n, args.frames, -1)
clips = torch.nn.functional.normalize(frames.mean(1), dim=-1)
text = torch.nn.functional.normalize(torch.cat(text), dim=-1)
n_tokens = np.array([len(processor.tokenizer(t)["input_ids"]) for t in texts])
np.save(args.out / "frame_embeddings.npy", frames.numpy().astype(np.float32))
np.save(args.out / "clip_embeddings.npy", clips.numpy().astype(np.float32))
np.save(args.out / "caption_embeddings.npy", text.numpy().astype(np.float32))
np.save(args.out / "caption_n_tokens.npy", n_tokens)
meta = {"model": MODEL, "revision": args.revision, "dtype": "bfloat16", "frame_indices": FRAMES.tolist(), "rows": f"clip 0..{args.n - 1}",
        "max_text_tokens": MAX_TOKENS, "captions_truncated": int((n_tokens > MAX_TOKENS).sum()), "median_caption_tokens": float(np.median(n_tokens)),
        "logit_scale": float(model.logit_scale.exp()), "torch": torch.__version__}
json.dump(meta, open(args.out / "meta.json", "w"), indent=1)
print(meta, frames.shape, clips.shape, text.shape, "peak GPU GB", torch.cuda.max_memory_allocated() / 1e9)
