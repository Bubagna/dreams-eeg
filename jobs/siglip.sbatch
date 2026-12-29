#!/bin/bash
#SBATCH --job-name=cb-siglip
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd ~/dreams
.venv/bin/python -W ignore scripts/embed_siglip.py --revision "$REV" $EXTRA
.venv/bin/python scripts/check_siglip.py "$DIR"
