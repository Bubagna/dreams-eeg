#!/bin/bash
#SBATCH --job-name=nullenc
#SBATCH --cpus-per-task=4
#SBATCH --mem=30G
#SBATCH --gres=gpu:1
#SBATCH --time=20:00:00
#SBATCH --output=/home/luigi/dreams/runs/cinebrain_clock/%x-%j.out
set -euo pipefail
cd ~/dreams/cinebrain_clock
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
P=~/dreams/.venv/bin/python
$P -u -W ignore null.py encoder -1 20 & a=$!
$P -u -W ignore null.py encoder 20 40 & b=$!
wait $a; wait $b
