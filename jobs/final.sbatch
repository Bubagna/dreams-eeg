#!/bin/bash
#SBATCH --job-name=cb-final
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=40G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
# The test episodes are evaluated once: final_test.py refuses to run twice on the same folder.
set -euo pipefail
cd ~/dreams
export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6
.venv/bin/python scripts/diag_validation.py runs/encoder_final
.venv/bin/python scripts/final_test.py runs/encoder_final
