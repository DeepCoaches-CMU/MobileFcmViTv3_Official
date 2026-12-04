"""
P0.5 — BUSI dataset manifest and label audit.

Checks, over the raw Kaggle release and both split manifests:
  1. per-class image / mask counts; every image has >=1 mask, every mask an image
  2. exact duplicates: file bytes (sha256) and decoded pixels (sha256 of the
     grayscale pixel array, catches re-encoded copies); same- vs cross-class
  3. near-duplicates: 64-bit difference hash (dHash) on a 9x8 grayscale
     thumbnail, all pairs with Hamming distance <= NEAR_T
  4. manifests: files exist, no masks, no overlap between partitions (by name,
     by bytes, by pixels, by near-duplicate), counts per class
  5. which raw images v2 excluded, and why
  6. class weights recomputed from the v2 TRAIN partition vs the hard-coded ones
  7. image size / mode summary

Outputs in audit/P0.5/: manifest_raw.csv (one row per raw image),
duplicates.csv, near_duplicates.csv, split_checks.json, summary.json

Usage (repo root): .venv/bin/python audit/P0.5/scripts/audit_dataset.py
"""
import collections
import csv
import hashlib
import itertools
import json
import os
import re

import numpy as np
from PIL import Image

RAW = 'datasets/BUSI_raw/Dataset_BUSI_with_GT'
OUT = 'audit/P0.5'
CLASSES = ['benign', 'malignant', 'normal']
NEAR_T = 8  # visually confirmed: 0-8 same scan; 9-10 mixed (see REPORT)
IMG_RE = re.compile(r'^(benign|malignant|normal) \((\d+)\)\.png$')
MASK_RE = re.compile(r'^(benign|malignant|normal) \((\d+)\)_mask(_\d+)?\.png$')
HARDCODED_W = [0.595, 1.238, 1.955]


def sha(b):
    return hashlib.sha256(b).hexdigest()


def dhash(img):
    g = np.asarray(img.convert('L').resize((9, 8), Image.LANCZOS), dtype=np.int16)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return int(''.join('1' if b else '0' for b in bits), 2)


def main():
    rows, masks = [], collections.defaultdict(list)
    unexpected = []
    for c in CLASSES:
        for f in sorted(os.listdir(os.path.join(RAW, c))):
            p = os.path.join(RAW, c, f)
            if MASK_RE.match(f):
                m = MASK_RE.match(f)
                masks[(c, f'{m.group(1)} ({m.group(2)}).png')].append(f)
                continue
            if not IMG_RE.match(f) or IMG_RE.match(f).group(1) != c:
                unexpected.append(f'{c}/{f}')
                continue
            b = open(p, 'rb').read()
            im = Image.open(p)
            im.load()
            px = np.asarray(im.convert('L'))
            rows.append({'class': c, 'file': f, 'path': p, 'bytes': len(b), 'sha256': sha(b),
                         'pixel_sha256': sha(px.tobytes() + str(px.shape).encode()),
                         'dhash': f'{dhash(im):016x}', 'width': im.width, 'height': im.height,
                         'mode': im.mode, 'n_masks': 0})
    for r in rows:
        r['n_masks'] = len(masks.get((r['class'], r['file']), []))
    orphan_masks = [(c, f) for (c, f) in masks if not any(r['class'] == c and r['file'] == f for r in rows)]

    # manifests
    old = json.load(open('data/BUSI_split.json'))
    v2 = json.load(open('data/BUSI_split_v2.json'))
    part = {}
    for name, m in (('old', old), ('v2', v2)):
        for s in m:
            for c in m[s]:
                for f in m[s][c]:
                    part.setdefault((c, f), {})[name] = s
    for r in rows:
        r['old_split'] = part.get((r['class'], r['file']), {}).get('old', 'EXCLUDED')
        r['v2_split'] = part.get((r['class'], r['file']), {}).get('v2', 'EXCLUDED')
    with open(f'{OUT}/manifest_raw.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=[k for k in rows[0] if k != 'path'])
        w.writeheader()
        w.writerows([{k: v for k, v in r.items() if k != 'path'} for r in rows])

    # exact duplicates
    dups = []
    for key in ('sha256', 'pixel_sha256'):
        g = collections.defaultdict(list)
        for r in rows:
            g[r[key]].append(r)
        for h, rs in g.items():
            if len(rs) > 1:
                dups.append({'kind': 'bytes' if key == 'sha256' else 'pixels', 'hash': h[:16],
                             'cross_class': len({r['class'] for r in rs}) > 1,
                             'members': ' | '.join(f"{r['class']}/{r['file']}[old:{r['old_split']},v2:{r['v2_split']}]" for r in rs)})
    with open(f'{OUT}/duplicates.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['kind', 'hash', 'cross_class', 'members'])
        w.writeheader()
        w.writerows(dups)

    # near duplicates
    hs = [int(r['dhash'], 16) for r in rows]
    near = []
    for i, j in itertools.combinations(range(len(rows)), 2):
        d = bin(hs[i] ^ hs[j]).count('1')
        if d <= NEAR_T:
            a, b = rows[i], rows[j]
            near.append({'hamming': d, 'a': f"{a['class']}/{a['file']}", 'b': f"{b['class']}/{b['file']}",
                         'same_bytes': a['sha256'] == b['sha256'], 'same_pixels': a['pixel_sha256'] == b['pixel_sha256'],
                         'size_a': f"{a['width']}x{a['height']}", 'size_b': f"{b['width']}x{b['height']}",
                         'cross_class': a['class'] != b['class'],
                         'old_a': a['old_split'], 'old_b': b['old_split'], 'v2_a': a['v2_split'], 'v2_b': b['v2_split'],
                         'v2_cross_partition': a['v2_split'] != b['v2_split'] and 'EXCLUDED' not in (a['v2_split'], b['v2_split'])})
    near.sort(key=lambda x: (x['hamming'], x['a']))
    with open(f'{OUT}/near_duplicates.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(near[0]) if near else ['hamming'])
        w.writeheader()
        w.writerows(near)

    # manifest checks
    by_key = {(r['class'], r['file']): r for r in rows}
    checks = {}
    for name, m in (('old', old), ('v2', v2)):
        ck = {'partitions': {s: {c: len(m[s][c]) for c in m[s]} for s in m}}
        ck['totals'] = {s: sum(len(v) for v in m[s].values()) for s in m}
        allf = [(c, f) for s in m for c in m[s] for f in m[s][c]]
        ck['missing_files'] = [f'{c}/{f}' for c, f in allf if (c, f) not in by_key]
        ck['mask_files_listed'] = [f'{c}/{f}' for c, f in allf if 'mask' in f]
        ck['name_overlap_between_partitions'] = len(allf) - len(set(allf))
        for key in ('sha256', 'pixel_sha256'):
            seen = collections.defaultdict(set)
            for s in m:
                for c in m[s]:
                    for f in m[s][c]:
                        if (c, f) in by_key:
                            seen[by_key[(c, f)][key]].add(s)
            ck[f'{key}_shared_across_partitions'] = sum(1 for v in seen.values() if len(v) > 1)
        pk = 'old_split' if name == 'old' else 'v2_split'
        ck['near_dup_pairs_across_partitions'] = sum(
            1 for n in near if by_key[tuple(n['a'].split('/', 1))][pk] != by_key[tuple(n['b'].split('/', 1))][pk]
            and 'EXCLUDED' not in (by_key[tuple(n['a'].split('/', 1))][pk], by_key[tuple(n['b'].split('/', 1))][pk]))
        ck['excluded_raw_images'] = [f"{r['class']}/{r['file']}" for r in rows if r[pk] == 'EXCLUDED']
        checks[name] = ck
    json.dump(checks, open(f'{OUT}/split_checks.json', 'w'), indent=2)

    tr = checks['v2']['partitions']['train']
    n = sum(tr.values())
    w_train = [round(n / (3 * tr[c]), 4) for c in CLASSES]
    summary = {
        'raw_images_per_class': collections.Counter(r['class'] for r in rows),
        'raw_images_total': len(rows),
        'mask_files_total': sum(len(v) for v in masks.values()),
        'images_with_multiple_masks': sum(1 for r in rows if r['n_masks'] > 1),
        'images_without_mask': [f"{r['class']}/{r['file']}" for r in rows if r['n_masks'] == 0],
        'orphan_masks': orphan_masks,
        'unexpected_files': unexpected,
        'exact_duplicate_groups': {'bytes': sum(d['kind'] == 'bytes' for d in dups),
                                   'pixels': sum(d['kind'] == 'pixels' for d in dups),
                                   'cross_class': sum(d['cross_class'] for d in dups)},
        'near_duplicate_pairs_hamming_le_%d' % NEAR_T: len(near),
        'near_duplicate_pairs_cross_class': sum(n['cross_class'] for n in near),
        'near_duplicate_pairs_across_v2_partitions': sum(n['v2_cross_partition'] for n in near),
        'image_modes': collections.Counter(r['mode'] for r in rows),
        'width_range': [min(r['width'] for r in rows), max(r['width'] for r in rows)],
        'height_range': [min(r['height'] for r in rows), max(r['height'] for r in rows)],
        'distinct_sizes': len({(r['width'], r['height']) for r in rows}),
        'class_weights_hardcoded_all780': HARDCODED_W,
        'class_weights_from_v2_train': dict(zip(CLASSES, w_train)),
        'paper_table1': {'benign': 437, 'malignant': 210, 'normal': 133},
        'paper_split': [545, 115, 120],
    }
    json.dump(summary, open(f'{OUT}/summary.json', 'w'), indent=2, default=list)
    print(json.dumps(summary, indent=2, default=list))
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != 'partitions'} for k, v in checks.items()}, indent=2))


if __name__ == '__main__':
    main()
