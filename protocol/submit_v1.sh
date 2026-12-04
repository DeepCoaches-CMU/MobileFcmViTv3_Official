#!/bin/bash
# Submit every protocol-v1 training run as one throttled array (50 tasks:
# 8 arms x 5 seeds + 2 arms x 5 grouped-CV folds; see protocol/tasks_v1.txt).
# Safe to resubmit: finished runs are skipped, interrupted runs resume.
set -euo pipefail
cd /home/jgibson2/projects/ultrascannet_reproduced
N=$(wc -l < protocol/tasks_v1.txt)
sbatch --array=0-$((N - 1))%${THROTTLE:-16} slurm_scripts/protocol_v1.slurm
