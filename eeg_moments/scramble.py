"""Subject 99: the data of subject 1 with the test videos randomly reassigned to the test trials of each session. For checking the code only."""
import os

import numpy as np
import pandas as pd

from emd import ROOT

src, dst, rng = ROOT / "sub-01", ROOT / "sub-99", np.random.default_rng(99)
dst.mkdir(exist_ok=True)
for f in ("eeg.npy", "eye.npy", "info.json"):
    if not (dst / f).exists():
        os.link(src / f, dst / f)
for f in ("trials.csv", "eye_trials.csv"):
    t = pd.read_csv(src / f)
    for s in range(1, 9):
        i = np.flatnonzero((t.session == s) & (t.video > 1000))
        t.loc[i, "video"] = rng.permutation(t.video.to_numpy()[i])
    t.to_csv(dst / f, index=False)
