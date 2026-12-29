#!/bin/bash
#SBATCH --job-name=cb-dl-s02
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=03:10:00
#SBATCH --output=logs/%x-%j.out
# Released preprocessed EEG of subject 2, same source as subject 1. Stays as one tar, read in place.
set -euo pipefail
date
d=/srv/projects/DREAMS/data/CineBrain/sub-0002
mkdir -p "$d"
for i in $(seq 200); do
  curl -sSL -C - --retry 5 --retry-delay 10 --speed-limit 10000 --speed-time 60 -o "$d/EEG_preprocessed_data.tar.part" \
    https://huggingface.co/datasets/Fudan-fMRI/CineBrain/resolve/main/sub-0002/EEG_preprocessed_data.tar && break
  sleep 15
done
echo "498d74e44265beadd43dde16c1fd29b226b77a0278bcd8ae479b6fc34615fe8e  $d/EEG_preprocessed_data.tar.part" | sha256sum -c
mv "$d/EEG_preprocessed_data.tar.part" "$d/EEG_preprocessed_data.tar"
echo "verified $(date)"
