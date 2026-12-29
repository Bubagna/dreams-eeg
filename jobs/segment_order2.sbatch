#!/bin/bash
#SBATCH --job-name=cb-seg-order2
#SBATCH --cpus-per-task=2
#SBATCH --mem=5G
#SBATCH --time=00:25:00
#SBATCH --output=logs/%x-%j.out
cd ~/dreams
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
.venv/bin/python scripts/check_segment_order2.py
