#!/bin/bash
# Protocol v3 smoke test: every arm, 2 epochs, 64 images per split; plus a determinism repeat.
#SBATCH --job-name=smoke_v3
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
rm -rf runs_v3_smoke runs_v3_smoke_b
for ARM in V3_nofcm V3_seg V3_fcm V3_mgfcm; do
  python protocol/v3/train_v3.py --arm $ARM --held BrEaST --seed 11 --epochs 2 --limit 64 --runs_dir runs_v3_smoke
done
python protocol/v3/train_v3.py --arm V3_mgfcm --held BrEaST --seed 11 --epochs 2 --limit 64 --runs_dir runs_v3_smoke_b
python - <<'PY'
import torch
a=torch.load('runs_v3_smoke/V3_mgfcm_BrEaST_seed11/last.pth.tar',map_location='cpu',weights_only=False)['state_dict']
b=torch.load('runs_v3_smoke_b/V3_mgfcm_BrEaST_seed11/last.pth.tar',map_location='cpu',weights_only=False)['state_dict']
print('weights identical:', all(torch.equal(a[k],b[k]) for k in a))
PY
# full-size timing: one epoch on the largest training fold
python protocol/v3/train_v3.py --arm V3_mgfcm --held BrEaST --seed 11 --epochs 1 --runs_dir runs_v3_smoke_t
