#!/bin/bash
#SBATCH --job-name=cb-offsets
#SBATCH --cpus-per-task=10
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd ~/dreams
export OMP_NUM_THREADS=10 OPENBLAS_NUM_THREADS=10
for a in "0.3 8 0.1" "0.5 8 0.01" "1 12 0.1"; do .venv/bin/python scripts/check_offsets.py $a scratch/sub01_beh; done
