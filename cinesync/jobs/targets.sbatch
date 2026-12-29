#!/bin/bash
#SBATCH --job-name=cs-targets
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
cd ~/dreams/cinesync/scripts
../.venv/bin/python targets.py siglip_test 7560:8100 4860:5400
../.venv/bin/python targets.py siglip_train 0:270 2700:2970 5400:5670
