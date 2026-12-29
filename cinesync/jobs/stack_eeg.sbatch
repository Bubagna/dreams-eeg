#!/bin/bash
#SBATCH --job-name=cs-eeg
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
cd ~/dreams/cinesync; mkdir -p data
R=/srv/projects/DREAMS/data/CineBrain
.venv/bin/python -I scripts/stack_data.py $R/sub-$S/EEG_preprocessed_data.tar data/eeg_sub$S.npy eeg
