#!/bin/bash
#SBATCH --job-name=cb-enc-s02-cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=20G
#SBATCH --time=03:20:00
#SBATCH --output=logs/%x-%j.out
# Fallback of the protocol: only if the GPU job ($1) has not started by 05:00.
set -euo pipefail
cd ~/dreams
s=$(squeue -h -j "$1" -o %T 2>/dev/null || true)
if [ "$s" = PENDING ]; then scancel "$1"; else echo "GPU job $1: ${s:-finished}; nothing to do"; exit 0; fi
sleep 10
[ "$(sacct -n -X -j "$1" -o state%20 | tr -d ' ' | cut -c1-9)" = CANCELLED ] && [ ! -e runs/encoder_final_sub02/test_results.json ]
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
D=/srv/projects/DREAMS/data/processed/cinebrain_sub02_raw
.venv/bin/python scripts/final_test_sub02.py $D runs/encoder_final_sub02 cpu
.venv/bin/python scripts/combine_subjects.py runs/encoder_final runs/encoder_final_sub02 runs/encoder_final_sub02/combined.json
