#!/bin/bash
#SBATCH --job-name=cb-order
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd ~/dreams
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
.venv/bin/python scripts/check_episode_order.py
