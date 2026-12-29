#!/bin/bash
#SBATCH --job-name=cb-drift
#SBATCH --cpus-per-task=10
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd ~/dreams
export OMP_NUM_THREADS=10 OPENBLAS_NUM_THREADS=10
.venv/bin/python scripts/check_raw_drift.py
