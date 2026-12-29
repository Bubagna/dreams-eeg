#!/bin/bash
#SBATCH --job-name=emd-dl
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=12:00:00
#SBATCH --output=/home/luigi/dreams/logs/%x-%j.out
# Usage: sbatch dl.sbatch PREFIX...
set -euo pipefail
umask 002
~/dreams/.venv/bin/python -I ~/dreams/eeg_moments/download.py /srv/projects/DREAMS/data/EEGMoments "$@"
