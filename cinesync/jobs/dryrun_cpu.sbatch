#!/bin/bash
#SBATCH --job-name=cs-drycpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
export PATH=$HOME/dreams/cinesync/.venv/bin:$PATH PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore CS_CPU=1 CUDA_VISIBLE_DEVICES=
cd ~/dreams/cinesync/scripts && python dryrun.py && python evaluate.py configs/dryrun.json && python stats.py dryrun && python figure.py configs/dryrun.json && echo "DRYRUN OK"
