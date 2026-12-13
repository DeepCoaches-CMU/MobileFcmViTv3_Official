#!/bin/bash
# Protocol v2 smoke test: 2 epochs per arm (fold 0, seed 11) + a repeat of V2_full to check determinism.
#SBATCH --job-name=pv2_smoke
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
export PYTHONPATH="$PWD" OMP_NUM_THREADS=8 CUBLAS_WORKSPACE_CONFIG=:4096:8
rm -rf runs_v2_smoke runs_v2_smoke_b
for A in V2_full V2_const V2_nofcm; do
  python protocol/v2/run_v2.py --arm $A --fold 0 --seed 11 --runs_dir runs_v2_smoke --extra --epochs=2
done
python protocol/v2/run_v2.py --arm V2_full --fold 0 --seed 11 --runs_dir runs_v2_smoke_b --extra --epochs=2
python - <<'P'
import json, torch
r = 'V2_full_fold0_seed11_splitV3'
for e in (0, 1):
    a = json.load(open(f'runs_v2_smoke/{r}/results/metrics_epoch_{e:04d}.json'))
    b = json.load(open(f'runs_v2_smoke_b/{r}/results/metrics_epoch_{e:04d}.json'))
    print('epoch', e, 'train_loss', a['train_loss'], b['train_loss'], 'identical' if a['train_loss'] == b['train_loss'] else 'DIFFERENT')
ka = torch.load(f'runs_v2_smoke/{r}/checkpoints/last.pth.tar', map_location='cpu', weights_only=False)
kb = torch.load(f'runs_v2_smoke_b/{r}/checkpoints/last.pth.tar', map_location='cpu', weights_only=False)
print('weights identical:', all(torch.equal(ka['state_dict'][k], kb['state_dict'][k]) for k in ka['state_dict']))
w = ka['state_dict']['fcm_fusion.proj.weight']
print('V2_full proj after 2 epochs: std %.2e absmax %.2e (moved off zero: %s)' % (w.std(), w.abs().max(), bool(w.abs().max() > 0)))
P
wc -l runs_v2_smoke/*/predictions/*.csv
