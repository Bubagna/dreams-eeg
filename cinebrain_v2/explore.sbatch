#!/bin/bash
#SBATCH --job-name=cbv2-explore
#SBATCH --cpus-per-task=8
#SBATCH --mem=36G
#SBATCH --time=06:00:00
#SBATCH --output=/home/luigi/dreams/runs/cinebrain_v2/%x-%j.out
set -euo pipefail
cd ~/dreams/cinebrain_v2
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
~/dreams/.venv/bin/python explore.py
~/dreams/.venv/bin/python verify.py
