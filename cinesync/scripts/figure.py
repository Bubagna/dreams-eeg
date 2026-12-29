"""The pre-chosen quartets, then clips drawn at random with a fixed seed, eight in all: middle frame of the true clip and of each condition. Usage: figure.py configs/plan.json"""
import json, sys
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from targets import ROOT, CLIPS, read
plan = json.load(open(ROOT / sys.argv[1])); run = ROOT / "runs" / plan["name"]; C = sorted({p["cond"] for p in plan["items"]})
ok = sorted(c for c in {p["clip"] for p in plan["items"]} if all((run / f"{c:06d}_{k}.npz").exists() for k in "AC"))
four = [c for c in ok if all((run / f"{c:06d}_{k}.npz").exists() for k in "BD")]; g = np.random.default_rng(8)
rest = [c for c in ok if c not in four]; pick = sorted(four[:4]) + sorted(int(c) for c in g.choice(rest, min(8 - len(four[:4]), len(rest)), replace=False))  # all quartets, then random pairs
T = dict(A="A: fMRI giusta, EEG giusto", B="B: fMRI giusta, EEG scambiato", C="C: fMRI scambiata, EEG giusto", D="D: fMRI ed EEG scambiati"); T.update(plan.get("titles", {}))
f, ax = plt.subplots(len(pick), len(C) + 1, figsize=(3.3 * (len(C) + 1), 2.25 * len(pick)), squeeze=False)
for r, c in enumerate(pick):
    for a, (t, p) in zip(ax[r], [("Clip vera", CLIPS / f"{c:06d}.mp4")] + [(T[k], run / f"{c:06d}_{k}.mp4") for k in C]):
        a.set_xticks([]); a.set_yticks([])
        if p.exists(): a.imshow(read(p)[16])
        else: a.text(.5, .5, "non generato", ha="center", va="center", color="0.5", transform=a.transAxes); [x.set_visible(False) for x in a.spines.values()]
        if r == 0: a.set_title(t, fontsize=10)
    ax[r, 0].set_ylabel(f"clip {c}", fontsize=9)
plt.tight_layout(); plt.savefig(run / "figure.png", dpi=130); print("figure with clips", [int(x) for x in pick])
