#!/bin/bash
#SBATCH --job-name=xp-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=50G
#SBATCH --time=12:00:00
#SBATCH --output=/home/luigi/dreams/logs/%x-%j.out
# Usage: sbatch multi.sbatch "SCRIPT ARGS" "SCRIPT ARGS" ...
set -uo pipefail
umask 002
export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONDONTWRITEBYTECODE=1
cd ~/dreams/cross_person
for c in "$@"; do
  date; echo "### $c"
  ~/dreams/.venv/bin/python $c || echo "FAILED $c"
done
date
echo "ALL DONE"
