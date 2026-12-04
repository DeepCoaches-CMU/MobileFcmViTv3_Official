"""
Copy one exported model (scripts/export_onnx.py output) into the Android app
and build the parity reference: N VALIDATION images (never test) with the
probabilities the Python pipeline (PIL/torchvision preprocessing + ONNX
Runtime CPU) produces for each precision variant. The app's "Parity test"
recomputes these on the device and compares.

Usage:
  python deploy/tools/prepare_assets.py --export deploy/models/E2_full_seedXX \
      --images datasets/BUSI_split_v3/validation --n 24
"""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from mobilefcmvitv3.utils.augmentation import build_val_transform  # noqa: E402

ASSETS = ROOT / 'deploy/android/app/src/main/assets'
VARIANTS = ['fp32', 'fp16', 'int8_dynamic']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--export', required=True)
    ap.add_argument('--images', default='datasets/BUSI_split_v3/validation')
    ap.add_argument('--n', type=int, default=24)
    a = ap.parse_args()
    assert 'test' not in Path(a.images).parts, 'reference images must not come from the test split'

    meta = json.load(open(os.path.join(a.export, 'model_meta.json')))
    pp = meta['preprocess']
    tf = build_val_transform(224, mean=tuple(pp['mean']), std=tuple(pp['std']))

    mdir, rdir = ASSETS / 'models', ASSETS / 'reference'
    for d in (mdir, rdir):
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
    shutil.copy(os.path.join(a.export, 'model_meta.json'), mdir)
    sess = {}
    for v in VARIANTS:
        shutil.copy(os.path.join(a.export, f'model_{v}.onnx'), mdir)
        sess[v] = ort.InferenceSession(os.path.join(a.export, f'model_{v}.onnx'), providers=['CPUExecutionProvider'])

    # balanced pick across classes, deterministic
    per_class = sorted(p for p in Path(a.images).iterdir() if p.is_dir())
    picks = []
    for i in range(a.n):
        files = sorted(per_class[i % len(per_class)].glob('*.png'))
        picks.append(files[(i // len(per_class)) * 7 % len(files)])
    refs = []
    for p in picks:
        name = f'{p.parent.name}__{p.name.replace(" ", "_")}'
        shutil.copy(p, rdir / name)
        x = tf(Image.open(p).convert('RGB')).unsqueeze(0).numpy()
        row = {'file': name, 'true_class': p.parent.name}
        for v in VARIANTS:
            row[f'probs_{v}'] = [float(t) for t in sess[v].run(None, {'input': x})[0][0]]
        refs.append(row)
    json.dump({'source_export': a.export, 'model_source': meta['source'], 'images_from': a.images,
               'images': refs, 'note': 'reference = PIL/torchvision preprocessing + onnxruntime CPU'},
              open(rdir / 'reference.json', 'w'), indent=1)
    total = sum(f.stat().st_size for f in ASSETS.rglob('*') if f.is_file()) / 1e6
    print(f'assets ready: {len(refs)} reference images, {total:.1f} MB in {ASSETS}')


if __name__ == '__main__':
    main()
