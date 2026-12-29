#!/bin/bash
#SBATCH --job-name=cb-stack
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd ~/dreams
dst=/srv/projects/DREAMS/data/extracted/CineBrain
mkdir -p "$dst" scratch
.venv/bin/python scripts/stack_eeg.py &
eeg=$!
tar xf /srv/projects/DREAMS/data/CineBrain/videos.tar -C "$dst" --no-same-permissions --no-same-owner
ls "$dst/clips" | wc -l
OMP_NUM_THREADS=1 .venv/bin/python scripts/visual_features.py
wait $eeg
