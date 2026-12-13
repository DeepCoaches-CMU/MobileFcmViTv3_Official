#!/bin/bash
# Protocol v4: one (arm, fold, seed) per array task from the task file given as $TASKS.
#SBATCH --job-name=pv4
#SBATCH --partition=preempt
#SBATCH --qos=preempt_qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --output=/home/jgibson2/projects/ultrascannet_reproduced/slurm_logs/%x_%A_%a.out
set -euo pipefail
cd /home/jgibson2/projects/ultrascannet_reproduced
source .venv/bin/activate
export PYTHONPATH="$PWD" OMP_NUM_THREADS=8 CUBLAS_WORKSPACE_CONFIG=:4096:8
LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$TASKS")
read -r ARM FOLD SEED <<< "$LINE"
echo "host=$(hostname) job=${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} restarts=${SLURM_RESTART_COUNT:-0} arm=$ARM fold=$FOLD seed=$SEED start=$(date -Is)"
nvidia-smi -L
python protocol/v4/train_v4.py --arm "$ARM" --fold "$FOLD" --seed "$SEED" ${V4_EXTRA:-}
echo "end=$(date -Is)"
