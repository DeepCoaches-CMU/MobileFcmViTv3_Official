#!/bin/bash
#SBATCH --job-name=smoke_v4
#SBATCH --partition=preempt
#SBATCH --qos=preempt_qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=2:00:00
#SBATCH --output=/home/jgibson2/projects/ultrascannet_reproduced/slurm_logs/%x_%j.out
set -euo pipefail
cd /home/jgibson2/projects/ultrascannet_reproduced
source .venv/bin/activate
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8
rm -rf runs_v4_smoke runs_v4_smoke_t
for ARM in T_convnext S_base S_ctx S_kd S_kd_ctx; do
  python protocol/v4/train_v4.py --arm $ARM --fold ALL --seed 11 --epochs 2 --limit 64 --runs_dir runs_v4_smoke
done
# full-size one-epoch timing: teacher, and KD+ctx student
python protocol/v4/train_v4.py --arm T_convnext --fold ALL --seed 11 --epochs 1 --runs_dir runs_v4_smoke_t
python protocol/v4/train_v4.py --arm S_kd_ctx --fold ALL --seed 11 --epochs 1 --runs_dir runs_v4_smoke_t
