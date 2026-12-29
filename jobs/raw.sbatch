#!/bin/bash
#SBATCH --job-name=cb-raw
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd ~/dreams
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
raw=/srv/projects/DREAMS/data/CineBrain_EEG_raw
.venv/bin/python scripts/raw_markers.py "$raw/extracted/sub01"
.venv/bin/python -W ignore scripts/raw_clean.py "$raw/extracted/sub01"
.venv/bin/python scripts/raw_match.py
.venv/bin/python scripts/check_raw_audio.py
