#!/bin/bash
#SBATCH --job-name=cb-s7
#SBATCH --cpus-per-task=10
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd ~/dreams
export OMP_NUM_THREADS=10 OPENBLAS_NUM_THREADS=10
.venv/bin/python scripts/check_season7.py
