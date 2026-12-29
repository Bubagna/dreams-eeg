#!/bin/bash
#SBATCH --job-name=cb-rep-s06
#SBATCH --cpus-per-task=6
#SBATCH --mem=18G
#SBATCH --time=02:30:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd ~/dreams
raw=/srv/projects/DREAMS/data/CineBrain_EEG_raw_sub06/extracted/sub06
test "$(ls -d $raw/sub06_090[1-8].mff | wc -l)" = 8
mkdir -p scratch/sub06_beh
.venv/bin/python -c "
import zipfile
z = zipfile.ZipFile('/srv/projects/DREAMS/data/CineBrain/beh_data.zip')
for i in range(11, 19): open(f'scratch/sub06_beh/sub06_{i}.csv', 'wb').write(z.read(f'sub06_beh/sub06_{i}.csv'))"
.venv/bin/python scripts/raw_markers.py "$raw"
export SUBJ=sub06 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
sed 's/ProcessPoolExecutor(4)/ProcessPoolExecutor(2)/' scripts/raw_clean.py > scripts/.raw_clean_2workers.py
.venv/bin/python -W ignore scripts/.raw_clean_2workers.py "$raw" 2>&1 | grep -v categories.xml
export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6
.venv/bin/python scripts/check_audio_subject.py
OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 .venv/bin/python -W ignore scripts/cut_replication.py clean runs/cut_replication_s06 sub06 2>&1 | grep -v categories.xml
.venv/bin/python -W ignore scripts/cut_replication.py run runs/cut_replication_s06 sub06
