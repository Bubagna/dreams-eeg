#!/bin/bash
#SBATCH --job-name=cbv2-dl
#SBATCH --cpus-per-task=6
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=/home/luigi/dreams/runs/cinebrain_v2/%x-%j.out
set -euo pipefail
cd ~/dreams/cinebrain_v2
PY=~/dreams/.venv/bin/python
quota -s | tail -1
$PY download_eeg.py
quota -s | tail -1
$PY audio_env.py
quota -s | tail -1
