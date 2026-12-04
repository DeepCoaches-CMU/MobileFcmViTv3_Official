"""
P3.3: accuracy of the deployed ONNX variants (fp32 / fp16 / int8_dynamic).
Writes one prediction CSV per variant (same schema as predict.py) so that
scripts/evaluate_predictions.py metrics / compare apply unchanged.

The v3 TEST split is refused: it was opened once (Protocol §6). Use validation and
the external BUS-UCLM set.

  python scripts/eval_onnx_variants.py --export deploy/models/E2_full_seed22_splitV3 \
      --images datasets/BUSI_split_v3/validation --manifest data/BUSI_split_v3.json --out audit/P3.3/val
  python scripts/eval_onnx_variants.py --export ... --images datasets/BUS_UCLM_all \
      --patient_regex '^([A-Z]+)_' --out audit/P3.3/external
"""
import argparse
import csv
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mobilefcmvitv3.scripts.predict import list_images, sha256  # noqa: E402
from mobilefcmvitv3.utils.augmentation import build_val_transform  # noqa: E402

VARIANTS = ['fp32', 'fp16', 'int8_dynamic']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--export', required=True)
    ap.add_argument('--images', required=True)
    ap.add_argument('--manifest', default=None)
    ap.add_argument('--patient_regex', default=None)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    assert 'test' not in Path(a.images).parts, 'the v3 test split was opened once; not again (Protocol §6)'
    meta = json.load(open(os.path.join(a.export, 'model_meta.json')))
    pp = meta['preprocess']
    tf = build_val_transform(224, mean=tuple(pp['mean']), std=tuple(pp['std']))
    classes, items = list_images(a.images)
    assert classes == meta['classes'], (classes, meta['classes'])
    groups = {}
    if a.manifest:
        m = json.load(open(a.manifest))
        groups = {k: g for g, ks in m.get('groups', {}).items() for k in ks}
    rx = re.compile(a.patient_regex) if a.patient_regex else None
    os.makedirs(a.out, exist_ok=True)
    sess = {}
    for v in VARIANTS:
        so = ort.SessionOptions(); so.intra_op_num_threads = 4
        sess[v] = ort.InferenceSession(os.path.join(a.export, f'model_{v}.onnx'), so, providers=['CPUExecutionProvider'])
    probs = {v: [] for v in VARIANTS}
    for _, p, _ in items:                     # stream: one image at a time (graph batch = 1)
        x = tf(Image.open(p).convert('RGB')).unsqueeze(0).numpy()
        for v in VARIANTS:
            probs[v].append(sess[v].run(None, {'input': x})[0][0])
    for v in VARIANTS:
        P = np.stack(probs[v])
        P = P / P.sum(1, keepdims=True)   # graph outputs softmax; renormalise fp16 rounding
        rows = []
        for (iid, p, y), pr in zip(items, P):
            pid = (rx.search(os.path.basename(p)).group(1) if rx else groups.get(iid, ''))
            k = int(pr.argmax())
            rows.append([iid, pid, p, sha256(p), y, classes[y], k, classes[k]] + [f'{x:.8f}' for x in pr])
        with open(os.path.join(a.out, f'{v}.csv'), 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['image_id', 'patient_id', 'path', 'sha256', 'true_label', 'true_name', 'pred_label',
                        'pred_name'] + [f'prob_{c}' for c in classes])
            w.writerows(sorted(rows))
        print(f'{v}: n={len(rows)} acc={np.mean([r[4] == r[6] for r in rows]):.4f}')


if __name__ == '__main__':
    main()
