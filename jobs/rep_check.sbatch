#!/bin/bash
#SBATCH --job-name=cb-rep-check
#SBATCH --cpus-per-task=6
#SBATCH --mem=18G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
# The replication script must reproduce the known numbers of subjects 1 and 2 before it is used on subject 6.
set -euo pipefail
cd ~/dreams
export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6
SUBJ=sub02 .venv/bin/python scripts/check_audio_subject.py
.venv/bin/python -W ignore scripts/cut_replication.py run runs/cut_replication_check sub01 sub02
.venv/bin/python - <<'PY'
import json
r = json.load(open("runs/cut_replication_check/results.json"))
a = json.load(open("runs/cut_response/results.json"))["primary"]
b = json.load(open("runs/cut_response/exploratory4.json"))["cuts, sound removed, posterior half (y < 0)"]
t = r["test2"]["cuts, sound removed, posterior half"]
print("old primary", {k: v for k, v in a.items() if not isinstance(v, (list, dict))})
print("new primary", {k: v for k, v in r["test1"].items() if not isinstance(v, (list, dict))})
print("old decoder", b)
print("new decoder", t)
assert abs(b["r0"] - t["r0"]) < 1e-6 and abs(b["p0"] - t["p0"]) < 0.002
PY
