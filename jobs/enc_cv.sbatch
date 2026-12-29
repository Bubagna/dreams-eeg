#!/bin/bash
#SBATCH --job-name=cb-enc-cv
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=40G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
# Usage: sbatch enc_cv.sbatch CONFIGS.json OUT.jsonl
set -euo pipefail
cd ~/dreams
export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6
.venv/bin/python scripts/train_encoder.py cv "$1" "$2"
