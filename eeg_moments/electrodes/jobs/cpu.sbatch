#!/bin/bash
#SBATCH --job-name=emd-elec
#SBATCH --cpus-per-task=7
#SBATCH --mem=36G
#SBATCH --time=12:00:00
#SBATCH --output=/home/luigi/dreams/logs/%x-%j.out
# Usage: sbatch cpu.sbatch SCRIPT ARGS...   (one thread per process: the scripts start 7 processes)
set -euo pipefail
umask 002
export OMP_NUM_THREADS=${THREADS:-1} OPENBLAS_NUM_THREADS=${THREADS:-1}
cd ~/dreams/eeg_moments/electrodes
date
~/dreams/.venv/bin/python "$@"
date
