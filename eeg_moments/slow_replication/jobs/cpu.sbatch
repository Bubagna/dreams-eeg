#!/bin/bash
#SBATCH --job-name=emd-slow
#SBATCH --cpus-per-task=7
#SBATCH --mem=36G
#SBATCH --time=12:00:00
#SBATCH --output=/home/luigi/dreams/logs/%x-%j.out
# Usage: sbatch cpu.sbatch SCRIPT ARGS...
set -euo pipefail
umask 002
export OMP_NUM_THREADS=7 OPENBLAS_NUM_THREADS=7
cd ~/dreams/eeg_moments/slow_replication
date
~/dreams/.venv/bin/python "$@"
date
