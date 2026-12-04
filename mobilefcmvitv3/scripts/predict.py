"""
P1.2 — write the per-sample prediction CSV for one checkpoint on one split.
This file is the single source of truth: every metric, table and figure is
computed from it by scripts/evaluate_predictions.py.

Schema (one row per image, sorted by image_id):
  image_id, patient_id, path, sha256, true_label, true_name,
  pred_label, pred_name, prob_<class> for each class
patient_id = proxy-patient group id from the split manifest (BUSI v3), or the
filename prefix for BUS-UCLM (real patient code), never empty for new runs.
A sidecar <csv>.meta.json records checkpoint hash, weights used, manifest hash.

The TEST split is gated: it needs --test_access_reason, and every access is
appended to protocol/test_access_log.csv (Protocol v1 §6).

Usage:
  python mobilefcmvitv3/scripts/predict.py --checkpoint RUN/checkpoints/model_best.pth.tar \
      --split validation --out RUN/predictions/val.csv
  python mobilefcmvitv3/scripts/predict.py --checkpoint ... --split test \
      --test_access_reason "P2.3 final evaluation, configs frozen" --out .../test.csv
  python mobilefcmvitv3/scripts/predict.py --checkpoint ... --data_dir datasets2/BUSI_split \
      --split all --patient_regex '^([A-Z]+)_' --out .../bus_uclm.csv
"""
import argparse
import csv
import getpass
import hashlib
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path

import torch
import yaml
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from mobilefcmvitv3.scripts.train import build_model  # noqa: E402
from mobilefcmvitv3.utils.augmentation import build_val_transform, norm_stats  # noqa: E402

TEST_LOG = 'protocol/test_access_log.csv'
SPLIT_DIRS = {'train': 'train', 'val': 'validation', 'validation': 'validation', 'test': 'test'}


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def list_images(root):
    classes = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))
    items = []
    for ci, c in enumerate(classes):
        for f in sorted(os.listdir(os.path.join(root, c))):
            if f.lower().endswith(('.png', '.jpg', '.jpeg')) and 'mask' not in f.lower():
                items.append((f'{c}/{f}', os.path.join(root, c, f), ci))
    return classes, items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--config', default=None, help='only for legacy checkpoints without an embedded cfg')
    ap.add_argument('--data_dir', default=None, help="defaults to cfg['data_dir']")
    ap.add_argument('--split', required=True, choices=['train', 'val', 'validation', 'test', 'all'])
    ap.add_argument('--manifest', default=None, help="split manifest with 'groups' (defaults to cfg['split_manifest'])")
    ap.add_argument('--patient_regex', default=None, help='derive patient_id from file name (e.g. BUS-UCLM)')
    ap.add_argument('--weights', default='selected', choices=['selected', 'raw', 'ema'])
    ap.add_argument('--out', required=True)
    ap.add_argument('--run_id', default='')
    ap.add_argument('--test_access_reason', default='')
    ap.add_argument('--batch_size', type=int, default=32)
    a = ap.parse_args()

    ckpt = torch.load(a.checkpoint, map_location='cpu', weights_only=False)
    cfg = ckpt.get('cfg')
    if cfg is None:
        if not a.config:
            sys.exit('legacy checkpoint without embedded cfg: pass --config')
        cfg = yaml.safe_load(open(a.config))
    cfg = dict(cfg)
    cfg['timm_pretrained'] = False  # weights come from the checkpoint

    data_dir = a.data_dir or cfg.get('data_dir')
    root = data_dir if a.split == 'all' else os.path.join(data_dir, SPLIT_DIRS[a.split])

    is_test = a.split == 'test'
    if is_test:
        if not a.test_access_reason:
            sys.exit('TEST split is locked: pass --test_access_reason (it is logged).')
        os.makedirs(os.path.dirname(TEST_LOG), exist_ok=True)
        new = not os.path.exists(TEST_LOG)
        with open(TEST_LOG, 'a', newline='') as f:
            w = csv.writer(f)
            if new:
                w.writerow(['timestamp', 'user', 'run_id', 'checkpoint', 'checkpoint_sha256', 'data_dir', 'reason'])
            w.writerow([datetime.now().isoformat(timespec='seconds'), getpass.getuser(), a.run_id,
                        a.checkpoint, sha256(a.checkpoint), data_dir, a.test_access_reason])

    which = a.weights
    if which == 'selected':
        which = ckpt.get('selected_weights')
        if which is None:
            sys.exit("checkpoint does not record 'selected_weights' (legacy run): pass --weights raw|ema explicitly")
    state = ckpt['ema_state_dict'] if which == 'ema' else ckpt['state_dict']
    state = {k.replace('module.', ''): v for k, v in state.items()}
    model = build_model(cfg)
    model.load_state_dict(state, strict=True)
    model = model.cuda().eval()

    classes, items = list_images(root)
    groups = {}
    manifest = a.manifest or cfg.get('split_manifest')
    if manifest and a.patient_regex is None:
        m = json.load(open(manifest))
        groups = {k: gid for gid, keys in m.get('groups', {}).items() for k in keys}
    rx = re.compile(a.patient_regex) if a.patient_regex else None

    mean, std = norm_stats(cfg)
    tf = build_val_transform(img_size=224, mean=mean, std=std)
    torch.backends.cudnn.benchmark = False
    probs = []
    with torch.no_grad():
        for i in range(0, len(items), a.batch_size):
            x = torch.stack([tf(Image.open(p).convert('RGB')) for _, p, _ in items[i:i + a.batch_size]]).cuda()
            out = model(x)
            out = out[0] if isinstance(out, (tuple, list)) else out
            probs.append(torch.softmax(out.float(), 1).cpu())
    probs = torch.cat(probs)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    rows = []
    for (iid, p, y), pr in zip(items, probs):
        if rx:
            mm = rx.search(os.path.basename(p))
            pid = mm.group(1) if mm else ''
        else:
            pid = groups.get(iid, '')
        k = int(pr.argmax())
        rows.append([iid, pid, p, sha256(p), y, classes[y], k, classes[k]] + [f'{v:.8f}' for v in pr.tolist()])
    with open(a.out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['image_id', 'patient_id', 'path', 'sha256', 'true_label', 'true_name',
                    'pred_label', 'pred_name'] + [f'prob_{c}' for c in classes])
        w.writerows(sorted(rows))
    meta = {'checkpoint': a.checkpoint, 'checkpoint_sha256': sha256(a.checkpoint),
            'checkpoint_epoch': ckpt.get('epoch'), 'weights_used': which,
            'selection_metric': ckpt.get('selection_metric'), 'data_root': root, 'split': a.split,
            'manifest': manifest, 'manifest_sha256': sha256(manifest) if manifest and os.path.exists(manifest) else None,
            'n': len(rows), 'missing_patient_id': sum(1 for r in rows if not r[1]),
            'input_norm': cfg.get('input_norm', 'imagenet'), 'precision': 'fp32',
            'created': datetime.now().isoformat(timespec='seconds'), 'run_id': a.run_id}
    json.dump(meta, open(a.out + '.meta.json', 'w'), indent=2)
    acc = sum(r[4] == r[6] for r in rows) / len(rows)
    print(f'{a.out}: n={len(rows)} acc={acc:.4f} weights={which} missing_patient_id={meta["missing_patient_id"]}')


if __name__ == '__main__':
    main()
