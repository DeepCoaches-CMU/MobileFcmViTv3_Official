#!/bin/bash
# P3.1 per-stage CPU profile on a dedicated allocation (no GPU needed).
#SBATCH --job-name=p31_profile
#SBATCH --partition=preempt
#SBATCH --qos=preempt_cpu_qos
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=4:00:00
#SBATCH --requeue
#SBATCH --output=/home/jgibson2/projects/ultrascannet_reproduced/slurm_logs/%x_%j.out
set -euo pipefail
cd /home/jgibson2/projects/ultrascannet_reproduced
source .venv/bin/activate
export PYTHONPATH="$PWD"
M=deploy/models/arch_only
python scripts/profile_pipeline.py --models $M/legacy_fcm $M/official_fcm $M/official_nofcm $M/mnv3 \
  --threads 1 4 --n 40 --reps 3 --out audit/P3.1/profile_server_cpu.json
