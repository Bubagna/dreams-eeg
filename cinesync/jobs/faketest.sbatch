#!/bin/bash
#SBATCH --job-name=cs-fake
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x-%j.out
cd ~/dreams/cinesync; rm -rf tmp/fake; mkdir -p tmp/fake; cp scripts/cond_analysis.py tmp/fake/; cp scripts/fake_cs_model.py tmp/fake/cs_model.py
cd tmp/fake && ../../.venv/bin/python -W ignore cond_analysis.py 05 identify && echo "FAKE OK"
