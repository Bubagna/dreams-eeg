#!/bin/bash
#SBATCH --job-name=cs-night
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=80G
#SBATCH --time=02:30:00
#SBATCH --output=logs/%x-%j.out
# usage: sbatch night.sbatch deadline_epoch plan [plan ...]   (plan = name of configs/<plan>.json)
# Each block generates for at most 110 minutes. It first queues its successor, so a crash does not stop the chain.
# When nothing is left, or after the deadline, the block runs the final analysis and the chain ends.
export PATH=$HOME/dreams/cinesync/.venv/bin:$PATH PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
cd ~/dreams/cinesync; D=$1; shift; now=$(date +%s)
left=$(python - "$@" <<'P'
import json, sys, os
print(sum(not os.path.exists(f"runs/{n}/{p['id']}.npz") for n in sys.argv[1:] for p in json.load(open(f"configs/{n}.json"))["items"]))
P
); echo "$(date) videos left: $left"
if [ "$left" -gt 0 ] && [ "$now" -lt "$D" ]; then
  sbatch --dependency=afterany:$SLURM_JOB_ID jobs/night.sbatch "$D" "$@"
  stop=$((now + 6600)); [ "$stop" -gt "$D" ] && stop=$D
  cd scripts; for n in "$@"; do python gen.py configs/$n.json $stop || exit 1; done
else
  cd scripts; python evaluate.py configs/$1.json && python stats.py $1 | tee ../runs/$1/stats.txt; python figure.py configs/$1.json; echo "FINAL ANALYSIS DONE"
fi
