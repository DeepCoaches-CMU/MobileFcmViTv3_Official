#!/bin/bash
# Protocol v3: one (arm, held-out site, seed) per array task; line N+1 of protocol/v3/tasks_v3.txt.
#SBATCH --job-name=pv3
#SBATCH --partition=preempt
#SBATCH --qos=preempt_qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --output=/home/jgibson2/projects/ultrascannet_reproduced/slurm_logs/%x_%A_%a.out
#SBATCH --error=/home/jgibson2/projects/ultrascannet_reproduced/slurm_logs/%x_%A_%a.err
set -euo pipefail
cd /home/jgibson2/projects/ultrascannet_reproduced
source .venv/bin/activate
export PYTHONPATH="$PWD"
export OMP_NUM_THREADS=8
export CUBLAS_WORKSPACE_CONFIG=:4096:8
LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" protocol/v3/tasks_v3.txt)
read -r ARM HELD SEED <<< "$LINE"
echo "host=$(hostname) job=${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} restarts=${SLURM_RESTART_COUNT:-0} arm=$ARM held=$HELD seed=$SEED start=$(date -Is)"
nvidia-smi -L
python protocol/v3/train_v3.py --arm "$ARM" --held "$HELD" --seed "$SEED" ${V3_EXTRA:-}
echo "end=$(date -Is)"
