#!/bin/bash
#SBATCH --job-name=emd-cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=/home/luigi/dreams/logs/%x-%j.out
# Usage: sbatch cpu.sbatch SCRIPT ARGS...
set -euo pipefail
umask 002
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
cd ~/dreams/eeg_moments
date
~/dreams/.venv/bin/python "$@"
date
