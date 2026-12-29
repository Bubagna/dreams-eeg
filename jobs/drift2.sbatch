#!/bin/bash
#SBATCH --job-name=cb-drift2
#SBATCH --cpus-per-task=6
#SBATCH --mem=30G
#SBATCH --time=00:40:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd ~/dreams
export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6
.venv/bin/python scripts/check_shared_drift.py
