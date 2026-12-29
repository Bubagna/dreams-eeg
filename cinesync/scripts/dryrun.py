"""Test the final analysis with true clips in place of generated ones: A is the true clip itself, C and D are the donor clips, B equals A.
Expected: A and B rank 1, A-B exactly 0, C and D far lower. Nothing here touches the generated videos. It also fills the cache of true features."""
import json, shutil
import numpy as np
from targets import ROOT, CLIPS
p = json.load(open(ROOT / "configs/main24.json")); p["name"] = "dryrun"; keep = [7911, 8050, 7841, 7702, 7934]; p["items"] = [q for q in p["items"] if q["clip"] in keep]; out = ROOT / "runs/dryrun"; out.mkdir(parents=True, exist_ok=True)
for q in p["items"]:
    src = q["clip"] if q["cond"] in "AB" else q["f"] + 2700
    shutil.copyfile(CLIPS / f"{src:06d}.mp4", out / f"{q['id']}.mp4"); np.savez(out / f"{q['id']}.npz", z=np.full((2, 2), float(src)))
json.dump(p, open(ROOT / "configs/dryrun.json", "w"))
