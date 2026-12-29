#!/bin/bash
#SBATCH --job-name=cb-s7-hyp
#SBATCH --cpus-per-task=6
#SBATCH --mem=30G
#SBATCH --time=00:40:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd ~/dreams
export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6
.venv/bin/python scripts/check_shared_lag.py &
OMP_NUM_THREADS=1 .venv/bin/python scripts/check_media_sync.py
wait
