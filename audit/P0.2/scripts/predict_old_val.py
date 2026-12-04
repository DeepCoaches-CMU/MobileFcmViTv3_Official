"""
P0.2 — regenerate per-sample predictions of the paper's headline checkpoint on
the OLD 156-image validation set (data/BUSI_split.json 'val'), rebuilt directly
from the raw Kaggle BUSI images (datasets/BUSI_split/ was rebuilt in July 2026
and no longer holds the April layout).

These predictions are NEW evidence regenerated on 2026-11-30 from frozen
checkpoints; they are not the original April prediction files (none exist).

For each checkpoint x weight set (state_dict / ema_state_dict) x precision
(amp / fp32) one CSV is written with schema:
  image_id, patient_id, path, sha256, true_label, true_name, pred_label,
  pred_name, prob_benign, prob_malignant, prob_normal

Usage (repo root):
  python audit/P0.2/scripts/predict_old_val.py --out_dir audit/P0.2/predictions
"""
import argparse
import csv
import hashlib
import json
import os
import sys
from contextlib import suppress
from functools import partial

import torch
import yaml
from PIL import Image

sys.path.insert(0, os.getcwd())
from mobilefcmvitv3.scripts.train import build_model  # noqa: E402  same factory as training
from mobilefcmvitv3.utils.augmentation import build_val_transform  # noqa: E402

CLASSES = ['benign', 'malignant', 'normal']  # BUSIDataset: sorted dir names
EXPECTED = {
    'data/BUSI_split.json': 'f725ef54048402084df728e556e50209964dff63dd253aa7b21f9275eaea6f49',
    'checkpoints/mobilefcmvitv3_s_BUSI/model_best.pth.tar':
        'e038339e1c091f645de6b00f45682104e61fd9bf365f81c6829bee96d01d00d4',
    'tuning/tune_05_augmix_oldsplit/checkpoints/model_best.pth.tar':
        '0145ca7f41a4af122a0688e5a4d5975d40a9461aee1b88b7aba46b349b54f3fd',
}
CHECKPOINTS = {
    'headline': 'checkpoints/mobilefcmvitv3_s_BUSI/model_best.pth.tar',
    'tune05april': 'tuning/tune_05_augmix_oldsplit/checkpoints/model_best.pth.tar',
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='tuning/tune_05_augmix.yaml')
    ap.add_argument('--raw_dir', default='datasets/BUSI_raw/Dataset_BUSI_with_GT')
    ap.add_argument('--out_dir', default='audit/P0.2/predictions')
    args = ap.parse_args()

    for p, h in EXPECTED.items():
        got = sha256(p)
        assert got == h, f'{p} changed since the P0.1 freeze: {got}'
    os.makedirs(args.out_dir, exist_ok=True)

    split = json.load(open('data/BUSI_split.json'))['val']
    samples = []
    for ci, c in enumerate(CLASSES):
        for fname in sorted(split[c]):  # BUSIDataset order: class, then sorted filename
            path = os.path.join(args.raw_dir, c, fname)
            assert os.path.isfile(path), path
            samples.append((fname, path, ci))
    assert len(samples) == 156, len(samples)
    hashes = {p: sha256(p) for _, p, _ in samples}

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    tf = build_val_transform(img_size=224)
    x = torch.stack([tf(Image.open(p).convert('RGB')) for _, p, _ in samples]).cuda()

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    for tag, ck in CHECKPOINTS.items():
        ckpt = torch.load(ck, map_location='cpu', weights_only=False)
        for wkey in ('state_dict', 'ema_state_dict'):
            model = build_model(cfg).cuda().eval()
            state = {k.replace('module.', ''): v for k, v in ckpt[wkey].items()}
            model.load_state_dict(state, strict=True)
            for prec, ctx in (('amp', partial(torch.amp.autocast, 'cuda')), ('fp32', suppress)):
                probs = []
                with torch.no_grad():
                    for i in range(0, len(x), 32):
                        with ctx():
                            out = model(x[i:i + 32])
                        out = out[0] if isinstance(out, (tuple, list)) else out
                        probs.append(torch.softmax(out.float(), 1).cpu())
                probs = torch.cat(probs)
                name = f'{tag}_{wkey.replace("_state_dict", "").replace("state_dict", "raw")}_{prec}'
                path = os.path.join(args.out_dir, f'P0.2_{name}_oldval156.csv')
                with open(path, 'w', newline='') as f:
                    w = csv.writer(f)
                    w.writerow(['image_id', 'patient_id', 'path', 'sha256', 'true_label', 'true_name',
                                'pred_label', 'pred_name'] + [f'prob_{c}' for c in CLASSES])
                    for (fname, p, y), pr in zip(samples, probs):
                        k = int(pr.argmax())
                        w.writerow([f'{CLASSES[y]}/{fname}', '', p, hashes[p], y, CLASSES[y], k, CLASSES[k]]
                                   + [f'{v:.8f}' for v in pr.tolist()])
                print(f'{name}: acc={(probs.argmax(1) == torch.tensor([s[2] for s in samples])).float().mean():.4f} -> {path}')


if __name__ == '__main__':
    main()
