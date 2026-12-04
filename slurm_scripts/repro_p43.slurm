#!/bin/bash
# P4.3 reproducibility check: retrain one protocol-v1 run (E2_full seed 11) into runs_repro/
# and compare its validation predictions with the original runs/ result.
#SBATCH --job-name=p43_repro
#SBATCH --partition=preempt
#SBATCH --qos=preempt_qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=6:00:00
#SBATCH --requeue
#SBATCH --output=/home/jgibson2/projects/ultrascannet_reproduced/slurm_logs/%x_%j.out
set -euo pipefail
cd /home/jgibson2/projects/ultrascannet_reproduced
source .venv/bin/activate
export PYTHONPATH="$PWD" OMP_NUM_THREADS=8
echo "host=$(hostname) start=$(date -Is)"; nvidia-smi -L
python protocol/run.py --arm E2_full --seed 11 --runs_dir runs_repro
R=E2_full_seed11_splitV3
python scripts/evaluate_predictions.py compare runs_repro/$R/predictions/val.csv runs/$R/predictions/val.csv \
    --json audit/P4.3/repro_compare_val.json
cat runs/$R/checkpoints/best.txt runs_repro/$R/checkpoints/best.txt
echo "end=$(date -Is)"
