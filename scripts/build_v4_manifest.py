"""Protocol v4 manifest and splits.

data/v4_manifest.csv = data/v3_manifest.csv + two FRESH external sites from BUS-CoT (figshare
10.6084/m9.figshare.29036876): BUDIAT and TUHD (benign/malignant, patient IDs, lesion masks). BUS-CoT's
BUSI and BUSBRA subsets are excluded (already in training); its web-scraped subsets (TFUSL, ROCO,
"Web data") are excluded (no licence, no patients). Images = BUS-CoT "cropped" images.

data/v4_splits.json
  folds.ALL: source_train / source_val = the 4 v3 sites, split by patient 85/15 within each site;
             target_calib / target_eval = each fresh site split by patient 20/80
  folds.<site> (LOSO, secondary): identical to data/v3_splits.json
Seed 20261205. Asserts: files exist; no dHash near-duplicate (<= 20 of 256 bits) between fresh and v3 images.
"""
import csv
import hashlib
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / 'scripts'))
from build_v3_manifest import split_patients  # noqa: E402  (re-running it rebuilds v3 files identically)

SEED = 20261205
BC = Path('datasets/_downloads/buscot/x/BUS-CoT')
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()

rows = list(csv.DictReader(open('data/v3_manifest.csv')))
meta = json.load(open('datasets/_downloads/buscot/fresh_subset.json'))
fresh = []
for k, v in sorted(meta.items()):
    lab = v['pathology_histology']['pathology'].lower()
    assert lab in ('benign', 'malignant'), lab
    img = BC / v['image_file']['cropped_image']
    masks = [BC / m for m in v['image_file']['lesion_masks'].values()]
    fresh.append(dict(site=v['dataset'], image=str(img), masks=';'.join(map(str, masks)), label=['benign', 'malignant'].index(lab),
                      label_name=lab, patient=f"{v['dataset']}:{v['patient_id']}", sha256=sha(img)))
for r in fresh:
    assert os.path.exists(r['image']) and all(os.path.exists(m) for m in r['masks'].split(';'))


def dhash(p, n=16):
    a = np.asarray(Image.open(p).convert('L').resize((n + 1, n), Image.BILINEAR), dtype=float)
    return (a[:, 1:] > a[:, :-1]).flatten()


H = np.array([dhash(r['image']) for r in rows])
mind = min(int((H != dhash(r['image'])).sum(1).min()) for r in fresh)
assert mind > 20, f'near-duplicate between fresh and v3 images (dHash {mind})'
assert not ({r['sha256'] for r in rows} & {r['sha256'] for r in fresh})

allrows = rows + fresh
with open('data/v4_manifest.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader(); w.writerows(allrows)

v3 = json.load(open('data/v3_splits.json'))
splits = {'seed': SEED, 'fresh_sites': ['BUDIAT', 'TUHD'], 'folds': dict(v3['folds'])}
allf = {'source_train': [], 'source_val': [], 'target_calib': [], 'target_eval': []}
for s in sorted({r['site'] for r in rows}):
    srows = [r for r in rows if r['site'] == s]
    va, tr = split_patients(srows, 0.15, random.Random(f'{SEED}-ALL-{s}'))
    allf['source_val'] += [r['image'] for r in srows if r['patient'] in va]
    allf['source_train'] += [r['image'] for r in srows if r['patient'] in tr]
for s in splits['fresh_sites']:
    srows = [r for r in fresh if r['site'] == s]
    cal, ev = split_patients(srows, 0.20, random.Random(f'{SEED}-fresh-{s}'))
    allf['target_calib'] += [r['image'] for r in srows if r['patient'] in cal]
    allf['target_eval'] += [r['image'] for r in srows if r['patient'] in ev]
splits['folds']['ALL'] = allf
json.dump(splits, open('data/v4_splits.json', 'w'), indent=1)

from collections import Counter  # noqa: E402
lab = {r['image']: (r['site'], r['label_name']) for r in allrows}
for k, v in allf.items():
    print(k, len(v), dict(Counter(lab[i] for i in v)))
print('fresh patients', {s: len({r['patient'] for r in fresh if r['site'] == s}) for s in splits['fresh_sites']})
print('min dHash fresh->v3', mind)
print('manifest sha256', sha('data/v4_manifest.csv'), '\nsplits sha256', sha('data/v4_splits.json'))
