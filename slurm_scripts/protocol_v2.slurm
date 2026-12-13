#!/bin/bash
# Protocol v2 training: one array task = one line of protocol/v2/tasks_v2.txt ("ARM FOLD SEED").
# ("ARM SEED [FOLD]"). Runs on the pre-emptible partition (the only one this
# account may use); --requeue + protocol/run.py's auto-resume make
# pre-emption safe. Submit with protocol/submit_v1.sh.
#SBATCH --job-name=pv2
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
LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" protocol/v2/tasks_v2.txt)
read -r ARM FOLD SEED <<< "$LINE"
echo "host=$(hostname) job=${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} restarts=${SLURM_RESTART_COUNT:-0} arm=$ARM fold=$FOLD seed=$SEED start=$(date -Is)"
nvidia-smi -L
python protocol/v2/run_v2.py --arm "$ARM" --fold "$FOLD" --seed "$SEED" ${V2_EXTRA:-}
echo "end=$(date -Is)"
