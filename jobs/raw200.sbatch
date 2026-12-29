#!/bin/bash
#SBATCH --job-name=cb-raw200
#SBATCH --cpus-per-task=8
#SBATCH --mem=50G
#SBATCH --time=00:40:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd ~/dreams
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
.venv/bin/python scripts/find_cuts.py
.venv/bin/python -W ignore scripts/raw_clean200.py
