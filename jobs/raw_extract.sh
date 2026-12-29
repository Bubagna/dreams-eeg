#!/bin/bash
# One-off: verify and unpack the raw EEG archive (already done).
set -euo pipefail
raw=/srv/projects/DREAMS/data/CineBrain_EEG_raw
echo "e1c2ee951f0292c57a60c0c5e7fe8bd84d8e4f5dee6add34410d17d7d1b26176  $raw/sub01.tar" | sha256sum -c
mkdir "$raw/extracted"
tar xf "$raw/sub01.tar" -C "$raw/extracted" --exclude='._*' --no-same-permissions --no-same-owner
~/dreams/.venv/bin/python ~/dreams/scripts/raw_inventory.py "$raw/extracted/sub01"
