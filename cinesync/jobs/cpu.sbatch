#!/bin/bash
#SBATCH --job-name=cs-cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
export PATH=$HOME/dreams/cinesync/.venv/bin:$PATH PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
cd ~/dreams/cinesync/scripts && python "$@"
