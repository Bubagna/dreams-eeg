#!/bin/bash
#SBATCH --job-name=cbv2-main
#SBATCH --cpus-per-task=8
#SBATCH --mem=36G
#SBATCH --time=03:00:00
#SBATCH --output=/home/luigi/dreams/runs/cinebrain_v2/%x-%j.out
set -euo pipefail
cd ~/dreams/cinebrain_v2
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
PY=~/dreams/.venv/bin/python
$PY file_checks.py
$PY align.py new
$PY align.py old
