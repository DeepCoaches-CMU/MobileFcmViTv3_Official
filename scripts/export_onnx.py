"""
P3 — export a trained model to ONNX for on-device inference (Android app in
deploy/android, ONNX Runtime Mobile), in FP32, FP16 and INT8 variants, and
check numerical parity against PyTorch.

The exported graph takes the PREPROCESSED tensor (1, 3, 224, 224) float32 and
returns class probabilities (softmax applied in-graph). Preprocessing is done
by the app exactly as in build_val_transform (resize short side 256 bicubic,
centre crop 224, scale to [0,1], then the model's normalisation, which is
written to <out>/model_meta.json).

Usage:
  python scripts/export_onnx.py --checkpoint runs/E2_full_seed11_splitV3/checkpoints/model_best.pth.tar \
      --out deploy/models/E2_full_seed11 [--parity_dir datasets/BUSI_split_v3/validation]
  python scripts/export_onnx.py --arch_only official_fcm --out ...   (random weights, for profiling)
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent.parent))
from mobilefcmvitv3.scripts.train import build_model  # noqa: E402
from mobilefcmvitv3.utils.augmentation import build_val_transform, norm_stats  # noqa: E402

ARCH_ONLY = {
    'legacy_fcm': {'backbone': 'legacy', 'input_norm': 'imagenet'},
    'official_fcm': {'backbone': 'official', 'input_norm': 'none'},
    'official_nofcm': {'backbone': 'official', 'use_fcm': False, 'input_norm': 'none'},
    'mnv3': {'model': 'timm:mobilenetv3_large_100', 'input_norm': 'imagenet'},
}
CLASSES = ['benign', 'malignant', 'normal']


class ProbWrapper(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        out = self.m(x)
        out = out[0] if isinstance(out, (tuple, list)) else out
        return torch.softmax(out, dim=1)


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def load(a):
    if a.arch_only:
        cfg = dict(ARCH_ONLY[a.arch_only])
        model = build_model(cfg)
        src = f'arch_only:{a.arch_only} (random weights)'
    else:
        ck = torch.load(a.checkpoint, map_location='cpu', weights_only=False)
        cfg = dict(ck['cfg'])
        cfg['timm_pretrained'] = False
        model = build_model(cfg)
        which = ck.get('selected_weights') or 'raw'
        st = ck['ema_state_dict'] if which == 'ema' else ck['state_dict']
        model.load_state_dict({k.replace('module.', ''): v for k, v in st.items()}, strict=True)
        src = {'checkpoint': a.checkpoint, 'sha256': sha256(a.checkpoint), 'weights': which,
               'epoch': ck.get('epoch')}
    return ProbWrapper(model).eval(), cfg, src


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--checkpoint')
    g.add_argument('--arch_only', choices=list(ARCH_ONLY))
    ap.add_argument('--out', required=True)
    ap.add_argument('--parity_dir', default=None, help='class-folder image dir for parity / INT8 calibration')
    ap.add_argument('--n_parity', type=int, default=64)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    model, cfg, src = load(a)

    x = torch.rand(1, 3, 224, 224)
    fp32 = os.path.join(a.out, 'model_fp32.onnx')
    torch.onnx.export(model, (x,), fp32, input_names=['input'], output_names=['probs'],
                      opset_version=17, dynamo=False)

    import onnx
    import onnxruntime as ort
    from onnxruntime.quantization import quantize_dynamic, QuantType
    from onnxruntime.transformers.float16 import convert_float_to_float16

    fp16 = os.path.join(a.out, 'model_fp16.onnx')
    m16 = convert_float_to_float16(onnx.load(fp32), keep_io_types=True)
    onnx.save(m16, fp16)
    int8 = os.path.join(a.out, 'model_int8_dynamic.onnx')
    # INT8 recipe (P3.3, chosen on validation 2026-12-02): dynamic INT8 for MatMul/Gemm only.
    # Quantising the convolutions (dynamic per-tensor, per-channel, or static QDQ calibrated on
    # train images) destroyed the trained E2_full model (val argmax agreement with FP32 0.18-0.44);
    # MatMul/Gemm-only kept 0.99. See audit/P3.3/REPORT.md.
    from onnxruntime.quantization.shape_inference import quant_pre_process
    pre = os.path.join(a.out, '_pre_quant.onnx')
    quant_pre_process(fp32, pre)
    quantize_dynamic(pre, int8, weight_type=QuantType.QInt8, op_types_to_quantize=['MatMul', 'Gemm'])
    os.remove(pre)

    # Parity: PyTorch FP32 vs each ONNX variant on real images (or random tensors)
    mean, std = norm_stats(cfg)
    if a.parity_dir:
        from PIL import Image
        tf = build_val_transform(224, mean=mean, std=std)
        paths = sorted(str(p) for p in Path(a.parity_dir).rglob('*.png'))[:a.n_parity]
        X = torch.stack([tf(Image.open(p).convert('RGB')) for p in paths])
    else:
        X = torch.rand(16, 3, 224, 224)
    with torch.no_grad():
        ref = torch.cat([model(X[i:i + 1]) for i in range(len(X))]).numpy()
    parity = {}
    for name, path in (('fp32', fp32), ('fp16', fp16), ('int8_dynamic', int8)):
        sess = ort.InferenceSession(path, providers=['CPUExecutionProvider'])
        out = np.concatenate([sess.run(None, {'input': X[i:i + 1].numpy()})[0] for i in range(len(X))])
        parity[name] = {'max_abs_prob_diff': float(np.abs(out - ref).max()),
                        'argmax_agreement': float((out.argmax(1) == ref.argmax(1)).mean()),
                        'n': len(X), 'size_mb': round(os.path.getsize(path) / 1e6, 3),
                        'sha256': sha256(path)}
    meta = {'source': src, 'classes': CLASSES, 'input': [1, 3, 224, 224],
            'preprocess': {'resize_short_side': 256, 'interpolation': 'bicubic', 'center_crop': 224,
                           'scale': '1/255', 'mean': list(mean), 'std': list(std), 'color': 'RGB'},
            'output': 'softmax probabilities, order = classes',
            'input_norm': cfg.get('input_norm', 'imagenet'),
            'parity_vs_pytorch_fp32': parity, 'parity_images': a.parity_dir or 'random tensors',
            'int8_recipe': 'quantize_dynamic QInt8, op_types MatMul+Gemm only (convs stay FP32)',
            'opset': 17, 'torch': torch.__version__, 'onnxruntime': ort.__version__}
    json.dump(meta, open(os.path.join(a.out, 'model_meta.json'), 'w'), indent=2)
    print(json.dumps(parity, indent=2))


if __name__ == '__main__':
    main()
