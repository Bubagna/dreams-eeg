#!/bin/bash
#SBATCH --job-name=cb-cutresp2
#SBATCH --cpus-per-task=8
#SBATCH --mem=50G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd ~/dreams
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
.venv/bin/python -W ignore scripts/cut_response2.py runs/cut_response
