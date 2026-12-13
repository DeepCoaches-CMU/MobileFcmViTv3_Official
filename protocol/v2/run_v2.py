"""
Protocol v2 runner: train one (arm, fold, seed) with the locked v2 config for a fixed
100 epochs, then score the FINAL raw weights on
  - the fold's held-out groups  -> predictions/cv.csv
  - BUS-UCLM (external)         -> predictions/external.csv
The v3 test split is never touched.

Usage: python protocol/v2/run_v2.py --arm V2_full --fold 0 --seed 11 [--extra --epochs=1]
"""
import argparse
import os
import subprocess
import sys

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BASE = 'protocol/v2/base_v2.yaml'
ARMS = 'protocol/v2/arms_v2.yaml'


def run_id(arm, fold, seed):
    return f'{arm}_fold{fold}_seed{seed:02d}_splitV3'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', required=True)
    ap.add_argument('--fold', type=int, required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--runs_dir', default='runs_v2')
    ap.add_argument('--extra', nargs=argparse.REMAINDER, default=[], help='train.py overrides (smoke tests only)')
    a = ap.parse_args()
    os.chdir(ROOT)
    arms = yaml.safe_load(open(ARMS))
    if a.arm not in arms['arms']:
        sys.exit(f'unknown arm {a.arm}; defined: {list(arms["arms"])}')
    rid = run_id(a.arm, a.fold, a.seed)
    out = os.path.join(a.runs_dir, rid)
    ckpt_dir, res_dir, pred_dir = (os.path.join(out, d) for d in ('checkpoints', 'results', 'predictions'))
    data_dir = f'datasets/BUSI_split_v3_kfold/fold{a.fold}'
    env = {**os.environ, 'PYTHONPATH': ROOT, 'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}

    overrides = [f'--{k}={v}' for k, v in (arms['arms'][a.arm] or {}).items()]
    overrides += [f'--checkpoint_dir={ckpt_dir}', f'--results_dir={res_dir}', f'--data_dir={data_dir}',
                  f'--run_id={rid}', f'--arm={a.arm}', f'--cv_fold={a.fold}']
    if not os.path.exists(os.path.join(ckpt_dir, 'best.txt')):
        resume = ['--resume'] if os.path.exists(os.path.join(ckpt_dir, 'last.pth.tar')) else []
        cmd = [sys.executable, 'mobilefcmvitv3/scripts/train.py', '-c', BASE, '--seed', str(a.seed),
               '--experiment', rid] + resume + overrides + a.extra
        print('+', ' '.join(cmd), flush=True)
        subprocess.run(cmd, check=True, env=env)
    else:
        print(f'{rid}: training finished - scoring only')

    os.makedirs(pred_dir, exist_ok=True)
    last = os.path.join(ckpt_dir, 'last.pth.tar')     # FINAL weights: no selection on the scored fold
    for split, ddir, extra, name in (('validation', data_dir, [], 'cv.csv'),
                                     ('all', 'datasets/BUS_UCLM_all', ['--patient_regex', '^([A-Z]+)_'], 'external.csv')):
        cmd = [sys.executable, 'mobilefcmvitv3/scripts/predict.py', '--checkpoint', last, '--weights', 'raw',
               '--split', split, '--data_dir', ddir, '--run_id', rid, '--out', os.path.join(pred_dir, name)] + extra
        print('+', ' '.join(cmd), flush=True)
        subprocess.run(cmd, check=True, env=env)


if __name__ == '__main__':
    main()
