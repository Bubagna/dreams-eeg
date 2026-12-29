#!/bin/bash
#SBATCH --job-name=cs-raw
#SBATCH --cpus-per-task=2
#SBATCH --mem=20G
#SBATCH --time=00:40:00
#SBATCH --output=logs/%x-%j.out
export PATH=$HOME/dreams/cinesync/.venv/bin:$PATH PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
cd ~/dreams/cinesync/scripts && python "$@"
