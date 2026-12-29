#!/bin/bash
#SBATCH --job-name=cb-dl-s06
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
# Raw EEG of subject 6 from the authors' ModelScope page. Only the season 9 training episodes are unpacked.
set -euo pipefail
raw=/srv/projects/DREAMS/data/CineBrain_EEG_raw_sub06
mkdir -p "$raw/extracted"
for i in $(seq 200); do
  curl -sSL -C - --retry 5 --retry-delay 10 --speed-limit 10000 --speed-time 60 -o "$raw/sub06.tar" \
    https://www.modelscope.cn/datasets/Jianxionggao/CineBrain_EEG_Raw/resolve/master/sub06.tar && break
  sleep 15
done
echo "234c2395fc450755020e3d740c45e77c7531a95e2b795f0ea6d7e393f6b8d33c  $raw/sub06.tar" | sha256sum -c
tar tf "$raw/sub06.tar" | grep -v '/\._' | grep -oE 'sub06_[0-9]{4}\.mff' | sort -u | tr '\n' ' '
tar xf "$raw/sub06.tar" -C "$raw/extracted" --wildcards '*sub06_090[1-8].mff*' --exclude='._*' --no-same-permissions --no-same-owner
find "$raw/extracted" -maxdepth 3 -name 'sub06_*.mff' | sort
date
