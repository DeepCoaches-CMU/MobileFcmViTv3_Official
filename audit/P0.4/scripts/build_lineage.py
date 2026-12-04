"""
P0.4 — checkpoint lineage and test-set-influence table.

Inputs (all frozen in P0.1): audit/P0.1/run_register_wandb.csv,
audit/P0.1/inventory.csv, data/BUSI_split.json, data/BUSI_split_v2.json,
and the checkpoint files themselves (epoch / top1 / optimizer step count).

Outputs:
  audit/P0.4/run_lineage.csv          one row per W&B run (117)
  audit/P0.4/checkpoint_lineage.csv   one row per model_best checkpoint on disk
  audit/P0.4/split_overlap.json       old split vs v2 split membership

Usage (repo root): .venv/bin/python audit/P0.4/scripts/build_lineage.py
"""
import csv
import glob
import json
import os
from datetime import datetime, timezone

import torch

REG = 'audit/P0.1/run_register_wandb.csv'
INV = 'audit/P0.1/inventory.csv'
OUT = 'audit/P0.4'

# Events established in P0.1/P0.2 and from file mtimes (UTC-4 local -> compare in local run-id time)
V2_TUNE01_READY = '20260722_103500'   # tune_01 (v2) best.txt written; earlier tune_01 path = April model
FIRST_TEST_LOOK = '20260722_195800'   # test_results/tune_05_augmix/test_metrics_test.json
VOC = 'mobilevitv3_S_voc_e50_7959'
IMNET = 'mobilevitv3_S_e300_7930'


def split_of(r):
    n = r['eval_n']
    exp = r['experiment']
    if n == '156':
        return 'old_val156'
    if n == '115':
        return 'v2_val115'
    if n in ('131', '133'):
        return 'v2_kfold_fold'
    if n in ('293', '137'):
        return 'mixed_BUSI+BUS-UCLM_val'
    if exp.startswith('mobilefcmvit2') or 'mamba' in exp.lower():
        return 'old_val156 (baseline, eval_n not logged)'
    return 'unknown (no eval logged)'


def init_of(r, t):
    w = r['pretrained_weights']
    if VOC in w:
        return 'VOC (no BUSI exposure)'
    if IMNET in w:
        return 'ImageNet (no BUSI exposure)'
    if w == '':
        return 'scratch'
    if 'tune_01' in w:
        return 'tune_01 v2 (trained v2-train, selected v2-val)' if t >= V2_TUNE01_READY \
            else 'tune_01 April (trained old-train, selected old-val)'
    if 'tune_05' in w:
        return 'tune_05 April (trained old-train, selected old-val)' if t < '20260701' \
            else 'tune_05 v2'
    return 'MISSING'


def verdict(r, t, split, init):
    exp = r['experiment']
    if split.startswith('unknown'):
        return 'IGNORE', 'crashed/aborted or no eval logged; no usable result'
    if split.startswith('old_val156'):
        why = 'old 624/156 split (no test partition); metrics are on the checkpoint-selection set'
        if 'tune_05 April' in init:
            why += '; warm-started from an already-converged April model (C5 circularity)'
        return 'RETIRE', why
    if split.startswith('mixed'):
        return 'RETIRE', 'trains/validates on BUS-UCLM too; not comparable to BUSI-only runs and voids BUS-UCLM as external (C10)'
    if split == 'v2_kfold_fold':
        if 'tune_01' in init:
            return 'INVALID (leak)', 'fold val images are in tune_01 v2 training data (documented 95-96% leak); superseded by VOC-init rerun'
        return 'EXPLORATORY', 'VOC init, folds from train+val only; image-level (not patient-grouped) folds, single seed -> rerun under P1.3 for E5'
    # v2 single split
    notes = []
    if 'tune_01 v2' in init:
        notes.append("init is tune_01 v2, itself selected on v2-val -> v2-val used twice; not a matched init vs VOC-init runs")
    # configs CREATED after the first test look; tune_02/03/04 reruns reuse April (pre-test) configs
    post_test_design = exp.startswith(('tune_07', 'tune_09', 'tune_10', 'tune_11'))
    if post_test_design:
        notes.append('config designed after the first v2-test look (2026-07-22 19:58)')
    elif t >= FIRST_TEST_LOOK:
        notes.append('rerun after the first test look, but of a config designed before it')
    if exp.startswith('tune_07'):
        notes.append('motivated by test-set normal-class recall (report.tex sec. tune_07)')
    if exp.startswith('tune_11'):
        notes.append('motivated by test-set error analysis (P0.1 / fcm-collapse notes)')
    if exp.startswith('tune_06'):
        return 'RETIRE', 'trains on BUS-UCLM (C10)'
    single = 'single seed' if not any(s in exp for s in ('seed7', 'seed42', 'seed123')) else 'part of a 3-seed group'
    notes.append(single)
    v = 'TEST-INFLUENCED' if post_test_design else 'EXPLORATORY'
    return v, 'v2 split; val-selected; ' + '; '.join(notes)


def main():
    rows = list(csv.DictReader(open(REG)))
    out = []
    for r in rows:
        t = r['wandb_run'][4:19]
        split = split_of(r)
        init = init_of(r, t)
        v, why = verdict(r, t, split, init)
        out.append({
            'wandb_run': r['wandb_run'], 'experiment': r['experiment'], 'git_commit': r['git_commit'],
            'commit_in_repo': r['commit_in_repo'], 'seed': r['seed'], 'checkpoint_dir': r['checkpoint_dir'],
            'init_weights': r['pretrained_weights'], 'init_lineage': init,
            'eval_split': split, 'eval_n': r['eval_n'], 'selection_rule': 'max val top1 over epochs (raw vs EMA, whichever higher)',
            'selection_set': split if split.startswith(('old', 'v2', 'mixed')) else '',
            'val_top1': r['val_top1'], 'after_first_test_look': t >= FIRST_TEST_LOOK,
            'verdict': v, 'reason': why,
        })
    with open(f'{OUT}/run_lineage.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)

    inv = {r['path']: r['sha256'] for r in csv.DictReader(open(INV))}
    ck_rows = []
    for p in sorted(glob.glob('tuning/*/checkpoints/model_best.pth.tar') +
                    glob.glob('ablation_results/*/checkpoints/model_best.pth.tar') +
                    glob.glob('checkpoints/*/model_best.pth.tar')):
        c = torch.load(p, map_location='cpu', weights_only=False)
        st = c.get('optimizer', {}).get('state', {})
        steps = int(st[0]['step']) if 0 in st and 'step' in st[0] else ''
        mtime = datetime.fromtimestamp(os.path.getmtime(p)).strftime('%Y%m%d_%H%M%S')
        ckdir = os.path.dirname(p)
        # producing run = latest run writing to this dir that started before the file mtime
        # '_oldsplit' dirs were renamed in July 2026; their April runs logged the un-suffixed dir
        old = '_oldsplit' in ckdir
        key = ckdir.replace('_oldsplit', '')
        cands = [r for r in out if r['checkpoint_dir'].rstrip('/').endswith(key) and r['wandb_run'][4:19] <= mtime
                 and (r['wandb_run'][4:12] < '20260701') == old and r['eval_split'] != 'unknown (no eval logged)']
        prod = max(cands, key=lambda r: r['wandb_run']) if cands else None
        ep = c.get('epoch')
        spe = round(steps / (ep + 1), 2) if steps != '' and ep is not None else ''
        ck_rows.append({
            'checkpoint': p, 'sha256_frozen': inv.get(p, 'NOT IN INVENTORY'), 'mtime_local': mtime,
            'epoch': ep, 'best_val_top1': c.get('top1', c.get('best_metric')),
            'optimizer_steps': steps, 'steps_per_epoch': spe,
            'producing_run': prod['wandb_run'] if prod else 'UNMATCHED',
            'init_lineage': prod['init_lineage'] if prod else '',
            'eval_split': prod['eval_split'] if prod else '',
            'verdict': prod['verdict'] if prod else 'UNMATCHED',
            'note': ('renamed from ' + key + ' in July 2026') if old else '',
        })
    with open(f'{OUT}/checkpoint_lineage.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(ck_rows[0]))
        w.writeheader()
        w.writerows(ck_rows)

    o = json.load(open('data/BUSI_split.json'))
    v2 = json.load(open('data/BUSI_split_v2.json'))
    S = lambda d, s: {(c, f) for c in d[s] for f in d[s][c]}
    ov = {s: {'n': len(S(v2, s)), 'in_old_train': len(S(v2, s) & S(o, 'train')),
              'in_old_val': len(S(v2, s) & S(o, 'val'))} for s in ('train', 'val', 'test')}
    json.dump(ov, open(f'{OUT}/split_overlap.json', 'w'), indent=2)
    from collections import Counter
    print(Counter(r['verdict'] for r in out))
    for r in ck_rows:
        print(r['checkpoint'][:62].ljust(62), r['epoch'], r['steps_per_epoch'], r['producing_run'][4:], r['verdict'])


if __name__ == '__main__':
    main()
