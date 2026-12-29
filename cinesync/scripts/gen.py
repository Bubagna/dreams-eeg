"""Generate the videos of a plan. Resumable: every video is saved on its own and finished videos are skipped. Usage: gen.py configs/plan.json [stop_epoch]
No new video is started after stop_epoch (seconds since 1970)."""
import json, sys, time
import imageio, numpy as np
from cs_model import *
plan = json.load(open(ROOT / sys.argv[1])); out = ROOT / "runs" / plan["name"]; out.mkdir(parents=True, exist_ok=True)
F, E = np.load(ROOT / plan["fmri"], mmap_mode="r"), np.load(ROOT / plan["eeg"], mmap_mode="r")
stop = float(sys.argv[2]) if len(sys.argv) > 2 else float("inf")
todo = [p for p in plan["items"] if not (out / f"{p['id']}.npz").exists()]
print(len(plan["items"]), "videos in the plan,", len(todo), "to do", flush=True)
if todo:
    m, _ = load(plan["subject"])
    for p in todo:
        if time.time() > stop: print("time limit reached"); break
        t = time.time(); c, uc = condition(m, F[5 * p["f"]: 5 * p["f"] + 5], E[5 * p["e"]: 5 * p["e"] + 5] * p.get("eeg_gain", 1.0))
        v, z = generate(m, c, uc, p["seed"]); assert np.isfinite(z).all()
        with imageio.get_writer(out / f"{p['id']}.mp4", fps=8, quality=9, macro_block_size=8) as w:
            for fr in v: w.append_data(fr)
        np.savez(out / f"{p['id']}.tmp.npz", z=z.astype(np.float16), frames=v[::4], cond=c["crossattn"].float().cpu().numpy().astype(np.float16))
        (out / f"{p['id']}.tmp.npz").rename(out / f"{p['id']}.npz")  # written last: marks the video as complete
        print(p["id"], f"{time.time() - t:.0f} s", flush=True)
print("finished")
