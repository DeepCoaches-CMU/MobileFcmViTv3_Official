"""Protocol v3, strategy 1 reference: score the 15 BUSI-only v2 V2_nofcm models (final raw weights) on the
v3 LOSO target splits of BUS_UCLM, BUS_BRA and BrEaST, in the same format as train_v3.py.

source_val for these models = their own v2 fold's held-out BUSI images (used only for temperature and the
source threshold, exactly as source_val is used for v3 models).
Output: runs_v3_ref/V2ref_<SITE>_seed<fold*100+seed>/{predictions/*.csv, final.json, DONE}
"""
import csv
import glob
import json
import os
import sys
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
from mobilefcmvitv3.scripts.train import build_model  # noqa: E402
from protocol.v3.train_v3 import SiteDataset, predict  # noqa: E402
from functools import partial  # noqa: E402

CLASSES = ['benign', 'malignant', 'normal']
SITES = ['BUS_UCLM', 'BUS_BRA', 'BrEaST']
base = yaml.safe_load(open('protocol/v3/base_v3.yaml'))
man = {r['image']: r for r in csv.DictReader(open(base['manifest']))}
for r in man.values():
    r['label'] = int(r['label'])
folds = json.load(open(base['splits']))['folds']
amp = partial(torch.amp.autocast, 'cuda')

for run in sorted(glob.glob('runs_v2/V2_nofcm_fold*_seed*_splitV3')):
    k, s = int(run.split('_fold')[1].split('_')[0]), int(run.split('_seed')[1].split('_')[0])
    ck = torch.load(f'{run}/checkpoints/last.pth.tar', map_location='cpu', weights_only=False)
    cfg = ck['cfg']
    model = build_model(cfg)
    model.load_state_dict(ck['state_dict'], strict=True)
    model = model.cuda().eval()
    vdir = f'datasets/BUSI_split_v3_kfold/fold{k}/validation'
    sv = [{'image': p, 'site': 'BUSI', 'patient': 'na', 'label': CLASSES.index(c), 'masks': ''}
          for c in CLASSES for p in sorted(glob.glob(f'{vdir}/{c}/*.png'))]
    for site in SITES:
        out = Path(f'runs_v3_ref/V2ref_{site}_seed{k * 100 + s}')
        (out / 'predictions').mkdir(parents=True, exist_ok=True)
        splits = {'source_val': sv, **{x: [man[i] for i in folds[site][x]] for x in ('target_calib', 'target_eval')}}
        res = {}
        for name, rows in splits.items():
            dl = DataLoader(SiteDataset(rows, False, cfg), batch_size=64, shuffle=False, num_workers=8)
            recs, _ = predict(model, dl, rows, out / 'predictions' / f'{name}.csv', amp)
            res[name] = {'n': len(recs)}
        json.dump({**res, 'source_run': run}, open(out / 'final.json', 'w'), indent=1)
        (out / 'DONE').write_text('ok\n')
        print(out, res, flush=True)
