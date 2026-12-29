#!/bin/bash
#SBATCH --job-name=cs-train
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=80G
#SBATCH --time=00:50:00
#SBATCH --output=logs/%x-%j.out
export PATH=$HOME/dreams/cinesync/.venv/bin:$PATH PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
cd ~/dreams/cinesync/scripts && python gen.py configs/train3.json && python train_check.py
