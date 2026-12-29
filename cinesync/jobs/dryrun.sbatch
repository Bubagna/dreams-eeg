#!/bin/bash
#SBATCH --job-name=cs-dryrun
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=30G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
export PATH=$HOME/dreams/cinesync/.venv/bin:$PATH PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
cd ~/dreams/cinesync/scripts && python dryrun.py && python evaluate.py configs/dryrun.json && python stats.py dryrun && python figure.py configs/dryrun.json && echo "DRYRUN OK"
