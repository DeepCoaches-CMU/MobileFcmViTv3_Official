#!/bin/bash
# Protocol v2 mechanism check (Protocol_v2.md §5b): FCM gate probe on the 30 V2_full/V2_const models.
#SBATCH --job-name=fcm_probe_v2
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
python scripts/analyze_fcm.py \
  --runs runs_v2/V2_full_fold*_seed*_splitV3 runs_v2/V2_const_fold*_seed*_splitV3 \
  --data_dir FOLD --ckpt last.pth.tar --weights raw --out audit/P2.2_v2
