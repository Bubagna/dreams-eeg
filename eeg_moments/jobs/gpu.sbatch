#!/bin/bash
#SBATCH --job-name=emd-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=40G
#SBATCH --time=06:00:00
#SBATCH --output=/home/luigi/dreams/logs/%x-%j.out
# Usage: sbatch cpu.sbatch SCRIPT ARGS...
set -euo pipefail
umask 002
export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6
cd ~/dreams/eeg_moments
date
~/dreams/.venv/bin/python "$@"
date
