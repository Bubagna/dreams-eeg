#!/bin/bash
#SBATCH --job-name=cbmany
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=/home/luigi/dreams/runs/cinebrain_clock/%x-%j.out
# Usage: sbatch many.sh "SCRIPT ARGS" "SCRIPT ARGS" ...   one after the other
set -euo pipefail
cd ~/dreams/cinebrain_clock
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
for a in "$@"; do echo "== $a"; ~/dreams/.venv/bin/python -u -W ignore $a; done
