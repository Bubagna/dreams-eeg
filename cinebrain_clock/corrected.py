"""Corrected p values and verdict, by the rule written on 31 December before the runs of null.py. Usage: corrected.py RESULTS_DIR"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import t as student

D, N = Path(sys.argv[1]), {"ridge": 60, "encoder": 40}
L = lambda n: json.load(open(D / n))
out = {}
for kind in N:
    runs = [L(f"null_{kind}_{i}.json") for i in range(N[kind])]
    for m in ("episode", "near"):
        v, sd = np.array([r[m]["obs"] for r in runs]), np.mean([r[m]["null_sd"] for r in runs])
        out[f"null {kind} {m}"] = {"runs": len(v), "mean": v.mean(), "sd": v.std(ddof=1), "sd_of_shift_test": sd, "ratio": v.std(ddof=1) / sd,
                                   "shift_p_below_0.05": int(sum(r[m]["p"] < 0.05 for r in runs)), "largest": v.max(), "values": v.round(5).tolist()}


def p(kind, m, obs):
    q = out[f"null {kind} {m}"]
    n = q["runs"]
    return {"obs": obs, "p": float(student.sf((obs - q["mean"]) / q["sd"] / np.sqrt(1 + 1 / n), n - 1)), "p_count": (1 + sum(x >= obs for x in q["values"])) / (1 + n)}


for name, kind, f, key in (("ridge right", "ridge", "ridge_main.json", "right clock"), ("ridge old", "ridge", "ridge_main.json", "old clock"),
                           ("ridge sound removed", "ridge", "ridge_sound.json", None), ("ridge loudness", "ridge", "ridge_control.json", "loudness"),
                           ("ridge wide (exploratory)", "ridge", "follow_wide.json", "right clock"),
                           ("ridge change, sound removed (exploratory)", "ridge", "follow_change.json", "right clock, sound removed"),
                           ("encoder right", "encoder", "encoder_main.json", "right clock"), ("encoder old", "encoder", "encoder_main.json", "old clock"),
                           ("encoder sound removed", "encoder", "encoder_sound.json", "right clock, sound removed"),
                           ("encoder loudness", "encoder", "encoder_control.json", "loudness")):
    r = L(f)
    r = r[key or next(k for k in r if "group" not in k)]
    out[name] = {m: p(kind, m, r[m]["obs"]) for m in ("episode", "near")}
out["second encoder"] = {"episode": p("encoder", "episode", L("second_encoder_95.json")["pooled"]["rank"])}

a, b = (out[k]["episode"]["p"] for k in ("ridge right", "encoder right"))
holm = dict(zip(("ridge", "encoder"), (min(1, 2 * a) if a <= b else max(a, min(1, 2 * b)), min(1, 2 * b) if b <= a else max(b, min(1, 2 * a)))))
q = out["null ridge episode"]
seen80 = q["mean"] + (1.645 + 0.842) * q["sd"]
seen = [k for k in holm if holm[k] < 0.05 and out[f"{k} right"]["near"]["p"] < 0.05 and out[f"{k} right"]["episode"]["obs"] > out[f"{k} old"]["episode"]["obs"]]
verdict = "seen" if seen else "not seen" if min(a, b) > 0.05 and seen80 <= 0.52 else "undecided"
if seen and all(out[f"{k} sound removed"]["episode"]["p"] > 0.05 for k in seen):
    verdict = "seen, but it may be only the sound"
out["verdict"] = {"holm": holm, "ridge_seen80": seen80, "models": seen, "verdict": verdict}
json.dump(out, open(D / "corrected.json", "w"), indent=1)
for k, v in out.items():
    print(k, json.dumps({a: b for a, b in v.items() if a != "values"}))
