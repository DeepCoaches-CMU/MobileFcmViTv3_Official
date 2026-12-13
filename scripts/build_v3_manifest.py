"""Protocol v3: build the multi-site manifest and the leave-one-site-out splits.

Sites (all with lesion masks):
  BUSI      datasets/BUSI_raw/Dataset_BUSI_with_GT  3 classes; proxy-patient groups from data/BUSI_split_v3.json
  BUS_UCLM  datasets2/BUSI_split{,_masks}           3 classes; patient = filename prefix (^[A-Z]+_)
  BUS_BRA   datasets/_downloads/busbra/x/BUSBRA      benign/malignant; patient = Case (bus_data.csv)
  BrEaST    datasets/_downloads/breast/x/...         benign/malignant/normal; one patient per case

Outputs
  data/v3_manifest.csv  one row per image: site, image, masks (';'-joined), label, label_name, patient, sha256
  data/v3_splits.json   for each held-out site S: source_train / source_val (other sites, split by patient,
                        85/15 within each site) and target_calib / target_eval (S, split by patient, 20/80).
All random choices use seed 20261204. Re-running reproduces the files byte-for-byte.
"""
import csv
import glob
import hashlib
import json
import os
import random
import re
import sys
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
CLASSES = ['benign', 'malignant', 'normal']
SEED = 20261204
rows = []


def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def add(site, img, masks, label, patient):
    rows.append(dict(site=site, image=str(img), masks=';'.join(map(str, masks)), label=CLASSES.index(label),
                     label_name=label, patient=f'{site}:{patient}', sha256=sha(img)))


# BUSI: proxy-patient groups; cross-label groups are excluded (as in v1/v2)
m = json.load(open('data/BUSI_split_v3.json'))
busi = Path('datasets/BUSI_raw/Dataset_BUSI_with_GT')
for gid, members in m['groups'].items():
    for rel in members:
        cls, name = rel.split('/')
        stem = name[:-4]
        masks = sorted(glob.glob(str(busi / cls / glob.escape(stem)) + '_mask*.png'))
        add('BUSI', busi / cls / name, masks, cls, gid)

# BUS-UCLM: patient = uppercase prefix
uc = Path('datasets2/BUSI_split')
for part in ('train', 'validation'):
    for cls in CLASSES:
        for p in sorted((uc / part / cls).glob('*.png')):
            mk = Path('datasets2/BUSI_split_masks') / part / cls / p.name
            add('BUS_UCLM', p, [mk] if mk.exists() else [], cls, re.match(r'^([A-Z]+)_', p.name).group(1))

# BUS-BRA: benign/malignant, patient = Case
bb = Path('datasets/_downloads/busbra/x/BUSBRA')
for r in csv.DictReader(open(bb / 'bus_data.csv')):
    add('BUS_BRA', bb / 'Images' / f"{r['ID']}.png", [bb / 'Masks' / f"mask_{r['ID'][4:]}.png"],
        r['Pathology'], r['Case'])

# BrEaST: parse the xlsx without openpyxl
bx = Path('datasets/_downloads/breast/BrEaST-Lesions-USG-clinical-data-Dec-15-2023.xlsx')
bd = Path('datasets/_downloads/breast/x/BrEaST-Lesions_USG-images_and_masks')
ns = {'m': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
with zipfile.ZipFile(bx) as z:
    ss = [''.join(t.itertext()) for t in ET.fromstring(z.read('xl/sharedStrings.xml')).findall('m:si', ns)]
    xr = []
    for r in ET.fromstring(z.read('xl/worksheets/sheet1.xml')).iter('{%s}row' % ns['m']):
        d = {}
        for c in r.findall('m:c', ns):
            v = c.find('m:v', ns)
            if v is not None:
                d[re.match(r'[A-Z]+', c.get('r')).group()] = ss[int(v.text)] if c.get('t') == 's' else v.text
        xr.append(d)
hdr = {v: k for k, v in xr[0].items()}
for d in xr[1:]:
    tum = d.get(hdr['Mask_tumor_filename'])
    add('BrEaST', bd / d[hdr['Image_filename']], [bd / tum] if tum and (bd / tum).exists() else [],
        d[hdr['Classification']], d[hdr['CaseID']])

# Checks: files exist; masks exist for every lesion image; no exact duplicates across sites
for r in rows:
    assert os.path.exists(r['image']), r['image']
    for mk in filter(None, r['masks'].split(';')):
        assert os.path.exists(mk), mk
nomask = Counter((r['site'], r['label_name']) for r in rows if not r['masks'] and r['label_name'] != 'normal')
by_sha = defaultdict(set)
for r in rows:
    by_sha[r['sha256']].add(r['site'])
cross = [s for s, v in by_sha.items() if len(v) > 1]
assert not cross, f'{len(cross)} byte-identical images shared between sites'

rows.sort(key=lambda r: (r['site'], r['image']))
with open('data/v3_manifest.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)


def split_patients(site_rows, frac, rng):
    """Split a site's patients into (frac, 1-frac), stratified by the patient's worst label
    (malignant > benign > normal) so both parts keep the class mix."""
    worst = {}
    for r in site_rows:
        lab = r['label_name']
        cur = worst.get(r['patient'])
        rank = {'malignant': 0, 'benign': 1, 'normal': 2}
        if cur is None or rank[lab] < rank[cur]:
            worst[r['patient']] = lab
    a, b = [], []
    for lab in ('malignant', 'benign', 'normal'):
        ps = sorted(p for p, l in worst.items() if l == lab)
        rng.shuffle(ps)
        k = round(frac * len(ps))
        a += ps[:k]
        b += ps[k:]
    return set(a), set(b)


sites = sorted({r['site'] for r in rows})
splits = {'seed': SEED, 'sites': sites, 'folds': {}}
for held in sites:
    rng = random.Random(f'{SEED}-{held}')
    fold = {'source_train': [], 'source_val': [], 'target_calib': [], 'target_eval': []}
    for s in sites:
        srows = [r for r in rows if r['site'] == s]
        if s == held:
            cal, ev = split_patients(srows, 0.20, rng)
            fold['target_calib'] += [r['image'] for r in srows if r['patient'] in cal]
            fold['target_eval'] += [r['image'] for r in srows if r['patient'] in ev]
        else:
            va, tr = split_patients(srows, 0.15, random.Random(f'{SEED}-{held}-{s}'))
            fold['source_val'] += [r['image'] for r in srows if r['patient'] in va]
            fold['source_train'] += [r['image'] for r in srows if r['patient'] in tr]
    splits['folds'][held] = fold
json.dump(splits, open('data/v3_splits.json', 'w'), indent=1)

# Report
print('images per site x class:')
for s in sites:
    c = Counter(r['label_name'] for r in rows if r['site'] == s)
    print(f"  {s:9s} {dict(c)}  patients={len({r['patient'] for r in rows if r['site'] == s})}")
print('lesion images without a mask:', dict(nomask))
lab = {r['image']: r['label_name'] for r in rows}
for held, f in splits['folds'].items():
    print(held, {k: (len(v), dict(Counter(lab[i] for i in v))) for k, v in f.items()})
print('manifest sha256', sha('data/v3_manifest.csv'), '\nsplits sha256', sha('data/v3_splits.json'))
