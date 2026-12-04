"""
Protocol v1 runner: train one (arm, seed[, fold]) with the locked config, then
write its VALIDATION prediction CSV. The test split is NOT touched here
(see protocol/evaluate_test.sh, run once after all training is finished).

Outputs: runs/<RUN_ID>/{checkpoints,results,predictions}/
RUN_ID = <arm>_seed<NN>_splitV3            (single split)
       = <arm>_fold<k>_seed<NN>_splitV3    (grouped CV)

Usage: python protocol/run.py --arm E2_full --seed 11 [--fold 0] [--extra --epochs=2]
"""
import argparse
import os
import subprocess
import sys

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = 'protocol/configs/base_v1.yaml'
ARMS = 'protocol/arms_v1.yaml'


def run_id(arm, seed, fold):
    return f'{arm}_fold{fold}_seed{seed:02d}_splitV3' if fold is not None else f'{arm}_seed{seed:02d}_splitV3'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--fold', type=int, default=None)
    ap.add_argument('--runs_dir', default='runs')
    ap.add_argument('--extra', nargs=argparse.REMAINDER, default=[], help='extra train.py overrides (smoke tests only)')
    a = ap.parse_args()
    os.chdir(ROOT)

    arms = yaml.safe_load(open(ARMS))
    if a.arm not in arms['arms']:
        sys.exit(f'unknown arm {a.arm}; defined: {list(arms["arms"])}')
    rid = run_id(a.arm, a.seed, a.fold)
    out = os.path.join(a.runs_dir, rid)
    ckpt_dir, res_dir, pred_dir = (os.path.join(out, d) for d in ('checkpoints', 'results', 'predictions'))
    data_dir = f'datasets/BUSI_split_v3_kfold/fold{a.fold}' if a.fold is not None else 'datasets/BUSI_split_v3'

    overrides = [f'--{k}={v}' for k, v in (arms['arms'][a.arm] or {}).items()]
    overrides += [f'--checkpoint_dir={ckpt_dir}', f'--results_dir={res_dir}', f'--data_dir={data_dir}',
                  f'--run_id={rid}', f'--arm={a.arm}']
    if a.fold is not None:
        overrides.append(f'--cv_fold={a.fold}')
    done = os.path.exists(os.path.join(ckpt_dir, 'best.txt'))
    if not done:
        resume = ['--resume'] if os.path.exists(os.path.join(ckpt_dir, 'last.pth.tar')) else []
        cmd = [sys.executable, 'mobilefcmvitv3/scripts/train.py', '-c', BASE, '--seed', str(a.seed),
               '--experiment', rid] + resume + overrides + a.extra
        print('+', ' '.join(cmd), flush=True)
        subprocess.run(cmd, check=True, env={**os.environ, 'PYTHONPATH': ROOT})
    else:
        print(f'{rid}: training already finished (best.txt present) — skipping to prediction')

    os.makedirs(pred_dir, exist_ok=True)
    cmd = [sys.executable, 'mobilefcmvitv3/scripts/predict.py', '--checkpoint',
           os.path.join(ckpt_dir, 'model_best.pth.tar'), '--split', 'validation',
           '--data_dir', data_dir, '--run_id', rid, '--out', os.path.join(pred_dir, 'val.csv')]
    print('+', ' '.join(cmd), flush=True)
    subprocess.run(cmd, check=True, env={**os.environ, 'PYTHONPATH': ROOT})


if __name__ == '__main__':
    main()
