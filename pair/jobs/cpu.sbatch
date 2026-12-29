#!/bin/bash
#SBATCH --job-name=pair
#SBATCH --cpus-per-task=10
#SBATCH --mem=40G
#SBATCH --time=12:00:00
#SBATCH --output=/home/luigi/dreams/logs/%x-%j.out
# Usage: sbatch cpu.sbatch SCRIPT ARGS...   (one BLAS thread per process: the scripts start their own processes)
set -euo pipefail
umask 002
export OMP_NUM_THREADS=${THREADS:-1} OPENBLAS_NUM_THREADS=${THREADS:-1}
cd ~/dreams/pair
date
~/dreams/.venv/bin/python -I "$@"
date
