"""Embeddings of the true clips: (a) SigLIP 2 frame embeddings from the pretrained model, all frames; saved per clip number."""
import sys, os
from pathlib import Path
import numpy as np, torch, av
from concurrent.futures import ThreadPoolExecutor
os.environ.setdefault("HF_HUB_OFFLINE", "1")
from transformers import AutoModel
if os.environ.get("CS_CPU"):  # only for tests of the code without the GPU
    torch.Tensor.cuda = lambda s, *a, **k: s; torch.nn.Module.cuda = lambda s, *a, **k: s
ROOT = Path.home() / "dreams/cinesync"
CLIPS = Path("/srv/projects/DREAMS/data/extracted/CineBrain/clips")
SIG = next((Path.home() / ".cache/huggingface/hub/models--google--siglip2-so400m-patch14-384/snapshots").glob("*"))


def read(p):
    with av.open(str(p)) as c:
        return np.stack([f.to_ndarray(format="rgb24") for f in c.decode(video=0)])[:33]


def prep(v):
    x = torch.from_numpy(np.ascontiguousarray(v)).cuda().permute(0, 3, 1, 2).float() / 127.5 - 1
    return torch.nn.functional.interpolate(x, (384, 384), mode="bicubic", antialias=True, align_corners=False).clamp(-1, 1)


class Siglip:
    def __init__(self): self.m = AutoModel.from_pretrained(SIG, dtype=torch.bfloat16).cuda().eval()
    @torch.no_grad()
    def __call__(self, v):
        o = self.m.vision_model(pixel_values=prep(v).to(torch.bfloat16)).pooler_output.float()
        return torch.nn.functional.normalize(o, dim=-1).cpu().numpy()


if __name__ == "__main__":
    clips = [k for a in sys.argv[2:] for k in range(*map(int, a.split(":")))]
    f = Siglip(); out = np.zeros((len(clips), 33, 1152), np.float32)
    with ThreadPoolExecutor(5) as ex:
        for a in range(0, len(clips), 20):  # small groups: a decoded clip takes 34 MB
            for j, v in enumerate(ex.map(lambda k: read(CLIPS / f"{k:06d}.mp4"), clips[a:a + 20]), a):
                out[j] = f(v)
    np.savez(ROOT / f"data/{sys.argv[1]}.npz", clips=np.array(clips), frames=out)
    print("done", out.shape)
