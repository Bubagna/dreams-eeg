#!/bin/bash
#SBATCH --job-name=cbclock
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=06:00:00
#SBATCH --output=/home/luigi/dreams/runs/cinebrain_clock/%x-%j.out
# Usage: sbatch [-J name] [-c cpus] [--gres=gpu:1] job.sbatch SCRIPT ARGUMENTS
set -euo pipefail
cd ~/dreams/cinebrain_clock
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
~/dreams/.venv/bin/python -u -W ignore "$@"
