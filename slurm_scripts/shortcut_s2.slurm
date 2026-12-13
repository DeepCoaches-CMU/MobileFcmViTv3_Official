#!/bin/bash
# Strategy 2 shortcut audit: score the 48 v3 models under 4 image conditions, then analyse.
#SBATCH --job-name=s2_shortcut
#SBATCH --partition=preempt
#SBATCH --qos=preempt_qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=6:00:00
#SBATCH --requeue
#SBATCH --output=/home/jgibson2/projects/ultrascannet_reproduced/slurm_logs/%x_%j.out
set -euo pipefail
cd /home/jgibson2/projects/ultrascannet_reproduced
source .venv/bin/activate
export PYTHONPATH="$PWD"
python protocol/s2/shortcut_audit.py score
python protocol/s2/shortcut_audit.py analyze
