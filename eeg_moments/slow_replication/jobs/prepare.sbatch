#!/bin/bash
#SBATCH --job-name=emd-slow
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=/home/luigi/dreams/logs/%x-%j.out
set -euo pipefail
umask 002
for s in 3 4 5 6; do
  echo "=== subject $s"
  ~/dreams/.venv/bin/python -I ~/dreams/eeg_moments/slow_replication/prepare_train.py /srv/projects/DREAMS/data/EEGMoments ~/dreams/scratch/eeg_moments $s
done
