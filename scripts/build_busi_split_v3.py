"""
P1.1 — build the BUSI v3 split: near-duplicate-grouped (proxy-patient) 70/15/15
train/val/test, plus 5 grouped CV folds over train+val.

BUSI publishes no patient IDs. Images are grouped into proxy-patient clusters
= connected components of the graph whose edges are image pairs that are
  (a) dHash (64-bit, 9x8 grayscale) Hamming distance <= DHASH_T, or
  (b) Pearson correlation >= CORR_T of 64x64 grayscale thumbnails
(criterion (b) follows the BUSI leakage literature; (a) was visually validated
in audit/P0.5). A cluster is never split across partitions or folds.
Clusters containing more than one class label are excluded entirely
(label-ambiguous; decision D-P0.5-3).

Assignment: clusters are shuffled with SEED, then, per class, greedily placed
(largest first) into the partition whose image count is furthest below its
70/15/15 target. Folds: same greedy procedure over train+val clusters, 5 bins.

Outputs:
  data/BUSI_split_v3.json  {train,val,test:{class:[files]}, folds:[{class:[files]}x5],
                            groups:{group_id:[class/file]}, excluded:{...}, meta:{...}}
  datasets/BUSI_split_v3/{train,validation,test}/{class}/<file>   (symlinks to raw)
  datasets/BUSI_split_v3_kfold/fold{k}/{train,validation}/{class}/<file>

Usage: .venv/bin/python scripts/build_busi_split_v3.py
"""
import hashlib
import itertools
import json
import os
import random
import re
import sys

import numpy as np
from PIL import Image

RAW = 'datasets/BUSI_raw/Dataset_BUSI_with_GT'
OUT_JSON = 'data/BUSI_split_v3.json'
OUT_DIR = 'datasets/BUSI_split_v3'
OUT_KFOLD = 'datasets/BUSI_split_v3_kfold'
CLASSES = ['benign', 'malignant', 'normal']
IMG_RE = re.compile(r'^(benign|malignant|normal) \((\d+)\)\.png$')
DHASH_T = 10
CORR_T = 0.98
FRACS = {'train': 0.70, 'val': 0.15, 'test': 0.15}
N_FOLDS = 5
SEED = 20261202
# Pairs judged same-patient by visual review of residual cross-partition pairs
# (audit/P1.1/REPORT.md). Each row adds a graph edge.
MANUAL_MERGES = 'audit/P1.1/manual_merges.csv'


def dhash(img):
    g = np.asarray(img.convert('L').resize((9, 8), Image.LANCZOS), dtype=np.int16)
    return int(''.join('1' if b else '0' for b in (g[:, 1:] > g[:, :-1]).flatten()), 2)


def thumb(img):
    t = np.asarray(img.convert('L').resize((64, 64), Image.BILINEAR), dtype=np.float64).ravel()
    t -= t.mean()
    return t / (np.linalg.norm(t) + 1e-12)


class UF:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a, b):
        self.p[self.find(a)] = self.find(b)


def greedy_assign(groups, names, fracs, rng):
    """groups: list of (gid, cls, [keys]); returns {gid: bin}. Per class, largest first."""
    out = {}
    for c in CLASSES:
        gs = [g for g in groups if g[1] == c]
        rng.shuffle(gs)
        gs.sort(key=lambda g: -len(g[2]))  # stable: ties keep shuffled order
        total = sum(len(g[2]) for g in gs)
        filled = {b: 0 for b in names}
        for gid, _, keys in gs:
            b = max(names, key=lambda b: fracs[b] * total - filled[b])
            out[gid] = b
            filled[b] += len(keys)
    return out


def main():
    rows = []
    for c in CLASSES:
        for f in sorted(os.listdir(os.path.join(RAW, c))):
            if IMG_RE.match(f):
                im = Image.open(os.path.join(RAW, c, f))
                im.load()
                b = open(os.path.join(RAW, c, f), 'rb').read()
                rows.append({'cls': c, 'file': f, 'key': f'{c}/{f}', 'sha256': hashlib.sha256(b).hexdigest(),
                             'dh': dhash(im), 'th': thumb(im)})
    n = len(rows)
    assert n == 780, n
    uf = UF(n)
    T = np.stack([r['th'] for r in rows])
    C = T @ T.T
    edges = {'dhash': 0, 'corr': 0, 'bytes': 0}
    for i, j in itertools.combinations(range(n), 2):
        hit = False
        if bin(rows[i]['dh'] ^ rows[j]['dh']).count('1') <= DHASH_T:
            edges['dhash'] += 1
            hit = True
        if C[i, j] >= CORR_T:
            edges['corr'] += 1
            hit = True
        if rows[i]['sha256'] == rows[j]['sha256']:
            edges['bytes'] += 1
            hit = True
        if hit:
            uf.union(i, j)
    import csv as _csv
    idx_of = {r['key']: i for i, r in enumerate(rows)}
    edges['manual'] = 0
    for m in _csv.DictReader(open(MANUAL_MERGES)):
        uf.union(idx_of[m['a']], idx_of[m['b']])
        edges['manual'] += 1
    comps = {}
    for i in range(n):
        comps.setdefault(uf.find(i), []).append(i)
    groups, excluded = [], {}
    for k, (root, idx) in enumerate(sorted(comps.items(), key=lambda kv: rows[min(kv[1])]['key'])):
        gid = f'g{k:04d}'
        classes = {rows[i]['cls'] for i in idx}
        keys = sorted(rows[i]['key'] for i in idx)
        if len(classes) > 1:
            excluded[gid] = keys
        else:
            groups.append((gid, classes.pop(), keys))

    rng = random.Random(SEED)
    part = greedy_assign(groups, ['train', 'val', 'test'], FRACS, rng)
    split = {s: {c: [] for c in CLASSES} for s in FRACS}
    for gid, c, keys in groups:
        split[part[gid]][c].extend(k.split('/', 1)[1] for k in keys)
    for s in split:
        for c in CLASSES:
            split[s][c].sort()

    dev = [g for g in groups if part[g[0]] in ('train', 'val')]
    fold_names = [f'f{k}' for k in range(N_FOLDS)]
    fpart = greedy_assign(dev, fold_names, {f: 1 / N_FOLDS for f in fold_names}, random.Random(SEED + 1))
    folds = [{c: [] for c in CLASSES} for _ in range(N_FOLDS)]
    for gid, c, keys in dev:
        folds[int(fpart[gid][1:])][c].extend(k.split('/', 1)[1] for k in keys)
    for fd in folds:
        for c in CLASSES:
            fd[c].sort()

    # ---- assertions ----
    key_part = {}
    for s in split:
        for c in CLASSES:
            for f in split[s][c]:
                assert f'{c}/{f}' not in key_part, f'{c}/{f} in two partitions'
                key_part[f'{c}/{f}'] = s
    gid_of = {k: gid for gid, _, keys in groups for k in keys}
    for gid, _, keys in groups:
        assert len({key_part[k] for k in keys}) == 1, f'group {gid} split across partitions'
    excl_keys = {k for ks in excluded.values() for k in ks}
    assert len(key_part) + len(excl_keys) == n
    assert not any('mask' in k for k in key_part)
    by_key = {r['key']: r for r in rows}
    for s1, s2 in itertools.combinations(FRACS, 2):
        a = [k for k, s in key_part.items() if s == s1]
        b = [k for k, s in key_part.items() if s == s2]
        assert not ({by_key[k]['sha256'] for k in a} & {by_key[k]['sha256'] for k in b}), (s1, s2, 'byte dup')
        ia = [rows.index(by_key[k]) for k in a]
        ib = [rows.index(by_key[k]) for k in b]
        assert C[np.ix_(ia, ib)].max() < CORR_T, (s1, s2, 'corr dup')
        dA = np.array([by_key[k]['dh'] for k in a], dtype=np.uint64)
        for k in b:
            x = np.bitwise_xor(dA, np.uint64(by_key[k]['dh']))
            assert min(bin(int(v)).count('1') for v in x) > DHASH_T, (s1, s2, k, 'dhash dup')
    fold_of = {}
    for fi, fd in enumerate(folds):
        for c in CLASSES:
            for f in fd[c]:
                assert f'{c}/{f}' not in fold_of
                fold_of[f'{c}/{f}'] = fi
    assert set(fold_of) == {k for k, s in key_part.items() if s in ('train', 'val')}
    for gid, _, keys in dev:
        assert len({fold_of[k] for k in keys}) == 1

    meta = {
        'task': 'P1.1', 'built': '2026-12-02', 'seed': SEED, 'raw_images': n,
        'grouping': f'connected components of (dHash<= {DHASH_T}) OR (64x64 thumb corr>= {CORR_T}) OR identical bytes OR manual merge ({MANUAL_MERGES})',
        'edges': edges, 'n_groups_kept': len(groups), 'n_groups_excluded': len(excluded),
        'n_images_excluded': len(excl_keys),
        'largest_group': max(len(g[2]) for g in groups),
        'multi_image_groups': sum(1 for g in groups if len(g[2]) > 1),
        'counts': {s: {c: len(split[s][c]) for c in CLASSES} for s in split},
        'fold_counts': [{c: len(fd[c]) for c in CLASSES} for fd in folds],
        'groups_per_partition': {s: sum(1 for g in groups if part[g[0]] == s) for s in FRACS},
        'patient_ids': 'NONE in BUSI; groups are proxy-patient clusters (lower bound on true patient grouping)',
        'assertions': 'passed: disjoint partitions; no group split; no byte/corr/dHash near-dup across partitions; folds disjoint and group-pure',
    }
    out = dict(split)
    out['folds'] = folds
    out['groups'] = {gid: keys for gid, _, keys in groups}
    out['excluded'] = excluded
    out['meta'] = meta
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, 'w') as f:
        json.dump(out, f, indent=1)

    raw_abs = os.path.abspath(RAW)
    dname = {'train': 'train', 'val': 'validation', 'test': 'test'}

    def link(dst_root, part_map):
        for d, sel in part_map.items():
            for c in CLASSES:
                os.makedirs(os.path.join(dst_root, d, c), exist_ok=True)
                for f in sel[c]:
                    dst = os.path.join(dst_root, d, c, f)
                    if not os.path.lexists(dst):
                        os.symlink(os.path.join(raw_abs, c, f), dst)

    for root in (OUT_DIR, OUT_KFOLD):
        if os.path.exists(root) and os.listdir(root):
            sys.exit(f'{root} exists and is not empty; refusing to overwrite (delete it deliberately to rebuild)')
    link(OUT_DIR, {dname[s]: split[s] for s in split})
    for k in range(N_FOLDS):
        tr = {c: sorted(f for j in range(N_FOLDS) if j != k for f in folds[j][c]) for c in CLASSES}
        link(os.path.join(OUT_KFOLD, f'fold{k}'), {'train': tr, 'validation': folds[k]})
    print(json.dumps(meta, indent=1))
    print('excluded groups:', json.dumps(excluded, indent=1))


if __name__ == '__main__':
    main()
