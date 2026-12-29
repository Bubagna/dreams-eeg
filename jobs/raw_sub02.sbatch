#!/bin/bash
#SBATCH --job-name=cb-raw-s02
#SBATCH --cpus-per-task=6
#SBATCH --mem=30G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd ~/dreams
export SUBJ=sub02 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
raw=/srv/projects/DREAMS/data/CineBrain_EEG_raw_sub02
echo "b2ea54ec82b2e3630f3944836eeb6ce0abfae83f7151bf592b5f8d736813819d  $raw/sub02.tar" | sha256sum -c
mkdir -p "$raw/extracted"
tar xf "$raw/sub02.tar" -C "$raw/extracted" --exclude='._*' --no-same-permissions --no-same-owner 2>/dev/null
dir=$(dirname "$(find "$raw/extracted" -maxdepth 3 -name 'sub02_*.mff' | sort | head -1)")
.venv/bin/python scripts/raw_inventory.py "$dir"
.venv/bin/python scripts/raw_markers.py "$dir"
.venv/bin/python -W ignore scripts/raw_clean.py "$dir" 2>&1 | grep -v categories.xml
export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6
.venv/bin/python scripts/check_raw_audio.py
