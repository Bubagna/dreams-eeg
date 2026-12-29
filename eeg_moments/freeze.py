"""Collects the choices made by cross-validation on the training videos of subject 1 into RUNS/frozen.json. Refuses to overwrite."""
import hashlib
import json
from pathlib import Path

from emd import RUNS

f = RUNS / "frozen.json"
assert not f.exists()
ridge, enc = json.load(open(RUNS / "cv_ridge.json")), json.load(open(RUNS / "cv_encoder.json"))
enc2 = json.load(open(RUNS / "cv_encoder2.json"))
top = lambda d: max(d, key=lambda k: d[k]["ensemble"])
code = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()[:16] for p in sorted(Path(__file__).parent.glob("*.py"))}
json.dump({"best": ridge["best"], "encoder_tuned": top(enc), "encoder_tuned_options": enc[top(enc)]["options"], "encoder_cv": enc[top(enc)],
           "encoder_repaired": top(enc2), "encoder_repaired_options": enc2[top(enc2)]["options"], "encoder_repaired_cv": enc2[top(enc2)], "code_sha256": code}, open(f, "w"), indent=1)
print(f.read_text())
