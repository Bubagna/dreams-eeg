#!/bin/bash
#SBATCH --job-name=cb-prep-s02
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd ~/dreams
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
.venv/bin/python -W ignore scripts/prepare_eeg_s9_sub02.py /srv/projects/DREAMS/data/processed/cinebrain_sub02
mkdir -p runs/encoder_final_sub02
cp -n runs/encoder_final/frozen.json runs/encoder_final_sub02/
# speed and function on the CPU, training episodes only, nothing is evaluated
.venv/bin/python - <<'PY'
import json, sys, time
from pathlib import Path
sys.path.insert(0, "scripts")
import retrieval_data
retrieval_data.OUT = Path("/srv/projects/DREAMS/data/processed/cinebrain_sub02")
import torch, train_encoder as te
te.DEV = "cpu"
c = json.load(open("runs/encoder_final_sub02/frozen.json"))["encoder"]
F = retrieval_data.load_frames(retrieval_data.TRAIN_EP)
E, Y = torch.tensor(te.eeg_for(c)), torch.tensor(te.Targets(F, c)(F))
t = time.time(); te.train(E, Y, {**c, "steps": 10}, 0); print("10 steps on 2 cores:", round(time.time() - t, 1), "s; EEG", tuple(E.shape))
PY
