"""
P3.1 — per-stage latency and memory profile of the inference pipeline.

Stages (each timed separately, per image):
  decode       PNG file -> RGB PIL image
  preprocess   resize 256 (bicubic) -> centre-crop 224 -> tensor -> normalise
  inference    model forward (ONNX Runtime CPU, or PyTorch CPU/GPU)
  postprocess  argmax over probabilities
  end_to_end   sum of the above, timed as one block
Reports median and p95 (ms) over N images x R repeats after W warm-up passes,
plus peak resident memory of a fresh process (VmHWM) and model file size.

NOT measured here: the paper's anisotropic diffusion / CLAHE preprocessing
(no implementation exists in the repo, P0.1 gaps item 6) and any phone; these
are desktop/server numbers (P3.2 measures the Android app).

Usage: python scripts/profile_pipeline.py --models DIR1 DIR2 ... --images datasets/BUSI_split_v3/validation \
           --out audit/P3.1/profile.json
Each DIR is an export_onnx.py output folder (model_fp32.onnx + model_meta.json).
"""
import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


def child(model_dir, variant, images, n, reps, warm, threads, backend):
    """Runs in a fresh process so peak memory (VmHWM) belongs to this config only."""
    import torch
    from PIL import Image
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from mobilefcmvitv3.utils.augmentation import build_val_transform
    meta = json.load(open(os.path.join(model_dir, 'model_meta.json')))
    pp = meta['preprocess']
    tf = build_val_transform(224, mean=tuple(pp['mean']), std=tuple(pp['std']))
    paths = sorted(str(p) for p in Path(images).rglob('*.png'))[:n]
    torch.set_num_threads(threads)
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(os.path.join(model_dir, f'model_{variant}.onnx'), so,
                                providers=['CPUExecutionProvider'])
    run = lambda x: sess.run(None, {'input': x.numpy()})[0]  # noqa: E731
    times = {k: [] for k in ('decode', 'preprocess', 'inference', 'postprocess', 'end_to_end')}
    for it in range(warm + reps):
        for p in paths:
            t0 = time.perf_counter()
            img = Image.open(p).convert('RGB')
            t1 = time.perf_counter()
            x = tf(img).unsqueeze(0)
            t2 = time.perf_counter()
            probs = run(x)
            t3 = time.perf_counter()
            int(np.argmax(probs))
            t4 = time.perf_counter()
            if it >= warm:
                for k, dt in zip(times, (t1 - t0, t2 - t1, t3 - t2, t4 - t3, t4 - t0)):
                    times[k].append(dt * 1000)
    hwm = None
    for line in open('/proc/self/status'):
        if line.startswith('VmHWM'):
            hwm = int(line.split()[1]) / 1024
    return {k: {'median_ms': float(np.median(v)), 'p95_ms': float(np.percentile(v, 95)), 'n': len(v)}
            for k, v in times.items()} | {'peak_rss_mb': hwm}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', nargs='+')
    ap.add_argument('--variants', nargs='+', default=['fp32', 'fp16', 'int8_dynamic'])
    ap.add_argument('--threads', nargs='+', type=int, default=[1, 4])
    ap.add_argument('--images', default='datasets/BUSI_split_v3/validation')
    ap.add_argument('--n', type=int, default=50)
    ap.add_argument('--reps', type=int, default=3)
    ap.add_argument('--warm', type=int, default=1)
    ap.add_argument('--out', required=True)
    ap.add_argument('--_child', nargs=7, default=None)
    a = ap.parse_args()
    if a._child:
        md, var, imgs, n, reps, warm, th = a._child
        print(json.dumps(child(md, var, imgs, int(n), int(reps), int(warm), int(th), 'ort')))
        return
    res = []
    for md in a.models:
        meta = json.load(open(os.path.join(md, 'model_meta.json')))
        for var in a.variants:
            for th in a.threads:
                cmd = [sys.executable, __file__, '--out', '-', '--_child', md, var, a.images,
                       str(a.n), str(a.reps), str(a.warm), str(th)]
                out = subprocess.run(cmd, capture_output=True, text=True,
                                     env={**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': str(th)})
                if out.returncode:
                    print(out.stderr[-2000:])
                    continue
                r = json.loads(out.stdout.strip().splitlines()[-1])
                r.update({'model': os.path.basename(md.rstrip('/')), 'variant': var, 'threads': th,
                          'model_size_mb': meta['parity_vs_pytorch_fp32'][var]['size_mb'],
                          'source': meta['source']})
                res.append(r)
                print(f"{r['model']:16s} {var:13s} t={th}  infer {r['inference']['median_ms']:7.2f}/{r['inference']['p95_ms']:7.2f}  "
                      f"e2e {r['end_to_end']['median_ms']:7.2f}/{r['end_to_end']['p95_ms']:7.2f} ms  "
                      f"decode {r['decode']['median_ms']:.2f} pre {r['preprocess']['median_ms']:.2f}  rss {r['peak_rss_mb']:.0f} MB", flush=True)
    cpu = subprocess.run(['lscpu'], capture_output=True, text=True).stdout
    model_name = next((l.split(':', 1)[1].strip() for l in cpu.splitlines() if l.startswith('Model name')), '')
    out = {'host': platform.node(), 'cpu': model_name, 'python': platform.python_version(),
           'backend': 'onnxruntime CPUExecutionProvider', 'images': a.images, 'n_images': a.n,
           'repeats': a.reps, 'results': res,
           'note': 'server CPU, not a phone; weights random for arch-only exports (latency independent of weights)'}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, 'w'), indent=2)


if __name__ == '__main__':
    main()
