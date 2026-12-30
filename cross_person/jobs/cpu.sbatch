#!/bin/bash
#SBATCH --job-name=xp-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=10G
#SBATCH --time=06:00:00
#SBATCH --output=/home/luigi/dreams/logs/%x-%j.out
# Usage: sbatch cpu.sbatch SCRIPT ARGS...
set -euo pipefail
umask 002
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
cd ~/dreams/cross_person
date
~/dreams/.venv/bin/python "$@"
date
