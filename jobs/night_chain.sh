#!/bin/bash
# Runs on the Spark (login, no computing): submits the night jobs one after the other, never more than two of mine (cb-*) in the queue.
cd ~/dreams
say() { echo "$(date +%H:%M:%S) $*"; }
room() { while [ "$(squeue -h -u "$USER" -o %j | grep -c '^cb-')" -ge 2 ]; do sleep 20; done; }
done_ok() { # waits for the end of job $1, true if it completed
  while [ -n "$(squeue -h -j "$1" 2>/dev/null)" ]; do sleep 20; done; sleep 5
  s=$(sacct -n -X -j "$1" -o state%20 | tr -d ' '); say "job $1 $s"; [ "$s" = COMPLETED ]; }
sub() { room; id=$(sbatch --parsable "$@") || { say "sbatch failed: $*"; return 1; }; say "submitted $id: $*"; }
(
  done_ok "$1" || { say "subject 6 download failed"; exit 1; }
  sub jobs/rep_check.sbatch && done_ok "$id" || { say "check failed, subject 6 not run"; exit 1; }
  sub jobs/cut_replication_s06.sbatch && done_ok "$id"
) &
(
  done_ok "$2" || { say "subject 2 download failed"; exit 1; }
  sub jobs/prep_s02.sbatch && done_ok "$id" || { say "subject 2 not prepared"; exit 1; }
  sub jobs/final_s02_gpu.sbatch || exit 1
  gpu=$id
  while [ "$(date +%H%M)" -lt 0500 ] || [ "$(date +%H%M)" -gt 2200 ]; do [ -z "$(squeue -h -j "$gpu" -t PENDING 2>/dev/null)" ] && break; sleep 30; done
  if [ -n "$(squeue -h -j "$gpu" -t PENDING 2>/dev/null)" ]; then sub jobs/final_s02_cpu.sbatch "$gpu" && done_ok "$id"; else done_ok "$gpu"; fi
) &
wait
say "chain finished"
