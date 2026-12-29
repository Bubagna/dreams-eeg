#!/bin/bash
#SBATCH --job-name=cb-enc-s02
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
# One evaluation of the test episodes of subject 2: final_test.py refuses to run twice on the same folder.
set -euo pipefail
cd ~/dreams
export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6
D=/srv/projects/DREAMS/data/processed/cinebrain_sub02_raw
.venv/bin/python scripts/final_test_sub02.py $D runs/encoder_final_sub02
.venv/bin/python scripts/combine_subjects.py runs/encoder_final runs/encoder_final_sub02 runs/encoder_final_sub02/combined.json
