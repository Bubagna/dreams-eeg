#!/bin/bash
#SBATCH --job-name=emd-slow
#SBATCH --cpus-per-task=7
#SBATCH --mem=36G
#SBATCH --time=06:00:00
#SBATCH --output=/home/luigi/dreams/logs/%x-%j.out
# Usage: precheck.sbatch SUBJECT...   leak check, then the whole analysis on shuffled targets
set -euo pipefail
umask 002
export OMP_NUM_THREADS=7 OPENBLAS_NUM_THREADS=7
cd ~/dreams/eeg_moments/slow_replication
for s in "$@"; do
  echo "=== subject $s"
  ~/dreams/.venv/bin/python check_rep.py leak $s
  ~/dreams/.venv/bin/python run_rep.py $s ~/dreams/runs/eeg_moments_slow_replication/dry/sub-0$s dry
done
