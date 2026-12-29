#!/bin/bash
#SBATCH --job-name=cs-fmri
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
cd ~/dreams/cinesync; mkdir -p data
R=/srv/projects/DREAMS/data/CineBrain
.venv/bin/python -I scripts/stack_data.py $R/sub-0001/fMRI_preprocessed_data.tar data/fmri_file_sub0001.npy fmri
.venv/bin/python -I scripts/compare_fmri_files.py data/fmri_file_sub0001.npy
