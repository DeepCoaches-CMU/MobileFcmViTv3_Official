#!/bin/bash
# Submit all protocol-v2 runs (45 = 3 arms x 5 folds x 3 seeds). Safe to resubmit
# only when no v2 task is running (finished runs are skipped, interrupted runs resume).
set -euo pipefail
cd /home/jgibson2/projects/ultrascannet_reproduced
N=$(wc -l < protocol/v2/tasks_v2.txt)
sbatch --array=0-$((N - 1))%${THROTTLE:-16} slurm_scripts/protocol_v2.slurm
