#!/bin/bash
#SBATCH --job-name=cb-ridge
#SBATCH --cpus-per-task=6
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd ~/dreams
export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6
.venv/bin/python scripts/train_ridge.py
