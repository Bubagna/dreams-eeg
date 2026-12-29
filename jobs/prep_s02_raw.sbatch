#!/bin/bash
#SBATCH --job-name=cb-prep-s02
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd ~/dreams
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
.venv/bin/python -W ignore scripts/prepare_eeg_s9_sub02_raw.py /srv/projects/DREAMS/data/processed/cinebrain_sub02_raw 2>&1 | grep -v categories.xml
mkdir -p runs/encoder_final_sub02
cp -n runs/encoder_final/frozen.json runs/encoder_final_sub02/
# speed and function on the CPU, training episodes only, nothing is evaluated
.venv/bin/python - <<'PY'
import json, sys, time
from pathlib import Path
sys.path.insert(0, "scripts")
import retrieval_data
retrieval_data.OUT = Path("/srv/projects/DREAMS/data/processed/cinebrain_sub02_raw")
import torch, train_encoder as te
te.DEV = "cpu"
c = json.load(open("runs/encoder_final_sub02/frozen.json"))["encoder"]
F = retrieval_data.load_frames(retrieval_data.TRAIN_EP)
E, Y = torch.tensor(te.eeg_for(c)), torch.tensor(te.Targets(F, c)(F))
t = time.time(); te.train(E, Y, {**c, "steps": 10}, 0); print("10 steps on 4 cores:", round(time.time() - t, 1), "s; EEG", tuple(E.shape))
PY

# are the 0.8 s segments of the other released files consecutive in time? jump at the border over the step inside a segment
.venv/bin/python - <<'PY'
import numpy as np
from pathlib import Path
h = Path.home() / "dreams"
for n, f, k in (("sub-0001", h / "scratch/eeg_1000hz_uv.npy", 20), ("sub-0002 season 9", h / "scratch/eeg_1000hz_uv_sub02_s9.npy", 10), ("sub-0005", h / "cinesync/data/eeg_sub0005.npy", 20)):
    A, o = np.load(f, mmap_mode="r"), []
    for i in range(k):
        v = np.asarray(A[i * 1350 + 200:i * 1350 + 500, :60]).astype(float)
        o.append(round(float(np.median(np.abs(v[1:, :, 0] - v[:-1, :, -1])) / np.median(np.abs(np.diff(v, axis=2)))), 1))
    print(n, A.shape, "border jump / inside step, per episode", o)
PY
