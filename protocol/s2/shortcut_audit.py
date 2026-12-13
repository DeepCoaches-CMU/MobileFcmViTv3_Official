"""Strategy 2: shortcut / context-reliance audit of the 48 protocol-v3 models (pre-registered in
protocol/s2/Protocol_S2.md). No training.

Image conditions (built at the original resolution from the lesion mask, then the standard
val transform: resize 256 bicubic, centre crop 224):
  A  original
  B  lesion erased:   region R = lesion mask dilated by 5 % of min(H, W) is filled by normalised
                      convolution of the surrounding image (smooth, texture-free fill)
  C  erase control:   the same-shaped region mirrored to the opposite side of the image
                      (horizontal, vertical or both: least overlap with R) is filled the same way.
                      Same artefact, lesion kept
  D  lesion only:     everything outside R is replaced by the mean intensity outside R
Only benign and malignant images (they have masks); metric = malignant-vs-benign AUC of P(malignant).

  python protocol/s2/shortcut_audit.py score        # GPU: writes results/s2_shortcut/scores.csv
  python protocol/s2/shortcut_audit.py analyze      # CPU: results/s2_shortcut/{results.json,SUMMARY.md}
  python protocol/s2/shortcut_audit.py examples     # figure with one example per site
"""
import csv
import glob
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
OUT = ROOT / 'results/s2_shortcut'
CONDS = ['A_original', 'B_lesion_erased', 'C_erase_control', 'D_lesion_only']
SITES = ['BUSI', 'BUS_UCLM', 'BUS_BRA', 'BrEaST']
ARMS = ['V3_nofcm', 'V3_seg', 'V3_fcm', 'V3_mgfcm']


def load_mask(paths, size):
    from protocol.v3.train_v3 import load_mask as lm
    return np.array(lm(paths, size)) > 0


def fill(img, region, sigma):
    """Normalised convolution: smooth fill of `region` from the pixels outside it."""
    """Multi-scale: each region pixel takes the fill from the smallest sigma (sigma, 2 sigma, 4 sigma, ...)
    at which at least 5 % of the Gaussian weight falls on outside pixels, so large regions have no hole."""
    w = (~region).astype(np.float32)
    out = img.astype(np.float32).copy()
    todo = region.copy()
    s = sigma
    while todo.any():
        den = ndi.gaussian_filter(w, s)
        ok = todo & ((den > 0.05) | (s > 4 * max(region.shape)))
        for c in range(img.shape[2]):
            num = ndi.gaussian_filter(img[..., c].astype(np.float32) * w, s)
            out[..., c][ok] = (num / np.maximum(den, 1e-6))[ok]
        todo &= ~ok
        s *= 2
    return np.clip(out, 0, 255).astype(np.uint8)


def conditions(img, mask):
    H, W = mask.shape
    r = 0.05 * min(H, W)
    R = ndi.distance_transform_edt(~mask) <= r
    sigma = max(4.0, 0.04 * min(H, W))
    cands = [R[:, ::-1], R[::-1, :], R[::-1, ::-1]]
    ov = [(c & R).sum() / max(R.sum(), 1) for c in cands]
    Rc = cands[int(np.argmin(ov))]
    D = img.copy()
    D[~R] = img[~R].reshape(-1, img.shape[2]).mean(0).astype(np.uint8)
    return ({'A_original': img, 'B_lesion_erased': fill(img, R, sigma), 'C_erase_control': fill(img, Rc, sigma),
             'D_lesion_only': D},
            {'area_mask': float(mask.mean()), 'area_region': float(R.mean()), 'control_overlap': float(min(ov))})


def val_tf(arr):
    import torchvision.transforms as T
    import torchvision.transforms.functional as TF
    im = Image.fromarray(arr)
    im = TF.center_crop(TF.resize(im, 256, T.InterpolationMode.BICUBIC), 224)
    return np.asarray(im)


class Edited:
    """Builds all four conditions for one image (worker-side)."""
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        import torch
        r = self.rows[i]
        img = np.array(Image.open(r['image']).convert('RGB'))
        mask = load_mask(r['masks'], (img.shape[1], img.shape[0]))
        cs, meta = conditions(img, mask)
        x = torch.stack([torch.from_numpy(val_tf(cs[c]).copy()).permute(2, 0, 1) for c in CONDS])  # uint8 (4,3,224,224)
        return x, i, json.dumps(meta)


def score():
    import torch
    from torch.utils.data import DataLoader
    from mobilefcmvitv3.scripts.train import build_model
    man = {r['image']: r for r in csv.DictReader(open('data/v3_manifest.csv'))}
    lesion = [r for r in man.values() if r['label_name'] != 'normal']
    print(f'building 4 conditions for {len(lesion)} lesion images', flush=True)
    cache, meta = {}, {}
    dl =DataLoader(Edited(lesion), batch_size=None, num_workers=8)
    for x, i, m in dl:
        cache[lesion[i]['image']] = x
        meta[lesion[i]['image']] = json.loads(m)
    folds = json.load(open('data/v3_splits.json'))['folds']
    OUT.mkdir(parents=True, exist_ok=True)
    f = open(OUT / 'scores.csv', 'w', newline='')
    w = csv.writer(f)
    w.writerow(['run', 'arm', 'held', 'seed', 'split', 'image', 'site', 'patient', 'label', 'area_mask', 'area_region',
                'control_overlap'] + [f'p_malig_{c}' for c in CONDS])
    for run in sorted(glob.glob('runs_v3/*_seed*')):
        name = os.path.basename(run)
        arm = next(a for a in ARMS if name.startswith(a + '_'))
        held, seed = name[len(arm) + 1:].rsplit('_seed', 1)
        ck = torch.load(f'{run}/last.pth.tar', map_location='cpu', weights_only=False)
        model = build_model(ck['cfg']); model.load_state_dict(ck['state_dict'], strict=True)
        model = model.cuda().eval()
        for split in ('source_val', 'target_eval'):
            imgs = [i for i in folds[held][split] if i in cache]
            for b in range(0, len(imgs), 32):
                chunk = imgs[b:b + 32]
                x = torch.stack([cache[i] for i in chunk]).cuda().float().div_(255)   # (n,4,3,224,224); input_norm none
                n = x.shape[0]
                with torch.no_grad(), torch.amp.autocast('cuda'):
                    p = torch.softmax(model(x.flatten(0, 1))[0].float(), 1)[:, 1].view(n, 4).cpu().numpy()
                for k, i in enumerate(chunk):
                    r = man[i]
                    w.writerow([name, arm, held, int(seed), split, i, r['site'], r['patient'], r['label_name'],
                                meta[i]['area_mask'], meta[i]['area_region'], meta[i]['control_overlap']] + list(p[k]))
        print(name, 'done', flush=True)
    f.close()


def auc(s, pos):
    pos = pos.astype(bool)
    n1, n0 = pos.sum(), (~pos).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    order = np.argsort(s, kind='mergesort'); r = np.empty(len(s)); r[order] = np.arange(1, len(s) + 1)
    r = (np.bincount(inv, weights=r) / cnt)[inv]
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def analyze(n_boot=2000):
    rows = list(csv.DictReader(open(OUT / 'scores.csv')))
    rng = np.random.default_rng(20261205)
    # unit: (arm, setting, site) where setting = in_domain (source_val, by site of origin) or held_out (target_eval)
    groups = defaultdict(lambda: defaultdict(list))     # key -> run -> rows
    for r in rows:
        setting = 'in_domain' if r['split'] == 'source_val' else 'held_out'
        groups[(r['arm'], setting, r['site'])][r['run']].append(r)
    res = {}
    keys = sorted(groups)
    for key in keys:
        runs = groups[key]
        def vals(sel):
            out = {}
            for c in CONDS:
                out[c] = np.mean([auc(np.array([float(x[f'p_malig_{c}']) for x in sel[r]]),
                                      np.array([x['label'] == 'malignant' for x in sel[r]])) for r in sel])
            return out
        point = vals(runs)
        # size baselines (model-free): lesion-mask area and erased-region area as malignancy scores
        anyrun = next(iter(runs.values()))
        lab = np.array([x['label'] == 'malignant' for x in anyrun])
        point['area_mask_auc'] = auc(np.array([float(x['area_mask']) for x in anyrun]), lab)
        point['area_region_auc'] = auc(np.array([float(x['area_region']) for x in anyrun]), lab)
        point['area_mask_auc'] = max(point['area_mask_auc'], 1 - point['area_mask_auc'])        # either direction
        point['area_region_auc'] = max(point['area_region_auc'], 1 - point['area_region_auc'])
        boots = []
        rnames = sorted(runs)
        pat = {rn: defaultdict(list) for rn in rnames}
        for rn in rnames:
            for x in runs[rn]:
                pat[rn][x['patient']].append(x)
        for _ in range(n_boot):
            pick = rng.choice(rnames, len(rnames), replace=True)
            sel = {}
            for j, rn in enumerate(pick):
                ps = list(pat[rn]); bp = rng.choice(len(ps), len(ps), replace=True)
                sel[f'{rn}#{j}'] = [x for b in bp for x in pat[rn][ps[b]]]
            v = vals(sel)
            v['B_minus_C'] = v['B_lesion_erased'] - v['C_erase_control']
            v['A_minus_D'] = v['A_original'] - v['D_lesion_only']
            boots.append(v)
        point['B_minus_C'] = point['B_lesion_erased'] - point['C_erase_control']
        point['A_minus_D'] = point['A_original'] - point['D_lesion_only']
        ci = {k: [float(np.nanpercentile([b[k] for b in boots], 2.5)), float(np.nanpercentile([b[k] for b in boots], 97.5))]
              for k in boots[0]}
        flag = (key[1] == 'in_domain' and ci['B_lesion_erased'][0] > 0.60
                and point['B_lesion_erased'] > point['area_region_auc'] + 0.05)
        res['|'.join(key)] = {'arm': key[0], 'setting': key[1], 'site': key[2], 'n_models': len(runs),
                              'n_images_per_model': float(np.mean([len(v) for v in runs.values()])),
                              'point': point, 'ci95': ci, 'context_reliance_flag': bool(flag)}
    json.dump(res, open(OUT / 'results.json', 'w'), indent=1)
    pc = lambda v: f'{100 * v:.1f}'
    md = ['# Strategy 2: shortcut / context-reliance audit (protocol v3 models)', '',
          'Malignant-vs-benign AUC (%) of P(malignant), mean over models [two-level 95 % CI: models, then patients]. '
          'in_domain = source_val images of a training site (unseen patients); held_out = target_eval of the held-out site. '
          'Area baseline = AUC of the erased-region area alone. Flag (pre-registered, in_domain only): '
          'B lower CI > 60 and B > area baseline + 5.', '',
          '| arm | setting | site | models | A original | B lesion erased | C erase control | D lesion only | B − C | A − D | area baseline | flag |',
          '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for k in sorted(res, key=lambda k: (ARMS.index(res[k]['arm']), res[k]['setting'], SITES.index(res[k]['site']))):
        v = res[k]; p, c = v['point'], v['ci95']
        cell = lambda m: f'{pc(p[m])} [{pc(c[m][0])}, {pc(c[m][1])}]'
        dcell = lambda m: f'{100 * p[m]:+.1f} [{100 * c[m][0]:+.1f}, {100 * c[m][1]:+.1f}]'
        md.append(f"| {v['arm']} | {v['setting']} | {v['site']} | {v['n_models']} | {cell('A_original')} | "
                  f"{cell('B_lesion_erased')} | {cell('C_erase_control')} | {cell('D_lesion_only')} | {dcell('B_minus_C')} | "
                  f"{dcell('A_minus_D')} | {pc(p['area_region_auc'])} | {'**YES**' if v['context_reliance_flag'] else 'no'} |")
    (OUT / 'SUMMARY.md').write_text('\n'.join(md) + '\n')
    print('\n'.join(md))


def examples():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    man = list(csv.DictReader(open('data/v3_manifest.csv')))
    pick = []
    for s in SITES:
        rs = [r for r in man if r['site'] == s and r['label_name'] == 'malignant']
        pick.append(rs[len(rs) // 3])
    fig, ax = plt.subplots(len(pick), 4, figsize=(10, 2.6 * len(pick)))
    for i, r in enumerate(pick):
        img = np.array(Image.open(r['image']).convert('RGB'))
        cs, _ = conditions(img, load_mask(r['masks'], (img.shape[1], img.shape[0])))
        for j, c in enumerate(CONDS):
            ax[i, j].imshow(val_tf(cs[c])); ax[i, j].axis('off')
            ax[i, j].set_title(f"{r['site']}: {c}" if j == 0 else c, fontsize=8)
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / 'conditions_examples.png', dpi=110)


if __name__ == '__main__':
    {'score': score, 'analyze': analyze, 'examples': examples}[sys.argv[1]]()
