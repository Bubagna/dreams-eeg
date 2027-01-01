#!/bin/bash
# Run on the server: submit one job as soon as the per-person limit of queued jobs (shared with other work) allows it.
until sbatch "$@" 2>/dev/null; do sleep 20; done
