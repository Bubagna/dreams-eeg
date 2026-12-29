#!/bin/bash
#SBATCH --job-name=cb-enc-sanity
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd ~/dreams
export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6
.venv/bin/python scripts/train_encoder.py sanity
