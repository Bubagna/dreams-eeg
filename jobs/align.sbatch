#!/bin/bash
#SBATCH --job-name=cb-align
#SBATCH --cpus-per-task=10
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd ~/dreams
OMP_NUM_THREADS=1 .venv/bin/python -W ignore scripts/visual_features.py
export OMP_NUM_THREADS=10 OPENBLAS_NUM_THREADS=10
for band in "1 12" "0.3 8"; do
  for map in "0-9 0-9" "10-17 10-17" "10-17 20-27" "0-9,10-17 0-9,20-27"; do
    .venv/bin/python scripts/check_alignment.py $band $map
  done
done
