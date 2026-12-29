#!/bin/bash
#SBATCH --job-name=cs-cond
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=80G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x-%j.out
# usage: sbatch gpu.sbatch script.py args...
export PATH=$HOME/dreams/cinesync/.venv/bin:$PATH PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
cd ~/dreams/cinesync/scripts && python "$@"
