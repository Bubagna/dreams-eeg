#!/bin/bash
# Runs on the Spark. Submits the preparation chain once; the marker file prevents a second submission after a dropped connection.
cd ~/dreams/cinesync; [ -f logs/chain1.ids ] && { cat logs/chain1.ids; exit 0; }
a=$(sbatch --parsable --export=ALL,S=0005 jobs/stack_eeg.sbatch) || exit 1
b=$(sbatch --parsable jobs/cpu.sbatch compare_weights.py)
c=$(sbatch --parsable --dependency=afterok:$a jobs/gpu.sbatch smoke.py 05 data/fmri_file_sub0001.npy data/eeg_sub0005.npy)
d=$(sbatch --parsable --dependency=afterany:$c jobs/gpu.sbatch cond_analysis.py 05)
echo "eeg=$a weights=$b smoke=$c cond05=$d" | tee logs/chain1.ids
