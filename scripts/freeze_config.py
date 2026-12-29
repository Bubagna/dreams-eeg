"""Write the frozen configuration for final_test.py. Selection used only the leave-episodes-out trials."""
import json
import sys
from pathlib import Path

from train_encoder import DEFAULT

run = Path(sys.argv[1])
run.mkdir(parents=True, exist_ok=True)
assert not (run / "frozen.json").exists()
json.dump({
    "selection": "highest within-episode mean percentile rank (level mean, last step) over 28 leave-episodes-out trials: raw_lowdim, "
                 "0.5180 with seeds 0-1 and 0.5134 with seeds 2-4",
    "encoder": {**DEFAULT, "depos": False, "dim": 32, "steps": 750},
    "level": "mean",
    "seeds": [0, 1, 2, 3, 4],
    "ridge": {"kind": "clip", "low": 0.5, "high": 40, "whiten": 0.0, "dim": 128, "power": 0.0, "depos": False, "local_s": 0.0, "alpha": 100, "level": "mean"},
    "audio": {**DEFAULT, "dim": 25, "loss_on": "seq", "mask_cos": 1.1, "steps": 250},
    "primary": "mean percentile rank among the clips of the same episode, 5-seed ensemble, circular shift test within the episode",
    "pass_if": "primary p < 0.05, and lower end of its block bootstrap interval above both the position-matched rank and the pairs-shuffled ensemble. "
               "Otherwise no learning curve",
}, open(run / "frozen.json", "w"), indent=1)
