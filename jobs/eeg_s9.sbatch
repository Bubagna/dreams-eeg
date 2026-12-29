#!/bin/bash
#SBATCH --job-name=cb-eeg-s9
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd ~/dreams
mkdir -p /srv/projects/DREAMS/data/processed/cinebrain_sub01
.venv/bin/python scripts/prepare_eeg_s9.py scratch/sub01_beh
.venv/bin/python scripts/check_outputs.py
