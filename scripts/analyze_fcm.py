"""
P2.2: what the FCM branch actually does in trained protocol-v1 models.

VALIDATION images only (never test). For every run given it measures:
  centers     pairwise cosine of the learned (L2-normalised) cluster centers: collapse check
  membership  normalised entropy H(U)/log K per pixel, mean max membership, cluster usage,
              within-image spatial std, and per-true-class cluster usage (do clusters track class?)
  gate        g = sigmoid(proj(U)) from AttentionFusion: mean, std across pixels within an image,
              std across images. If g is near-constant the branch is a fixed channel rescaling.
  ablate      macro-F1 on validation when U is replaced by its dataset mean (constant map). A drop
              means the spatial membership information is used. This is a probe, not the P2.3 ablation.
Across seeds: center-collapse and usage statistics per seed (mean ± SD), plus cluster-usage
profiles matched by Hungarian assignment.

Usage:
  python scripts/analyze_fcm.py --runs runs/E2_full_seed*_splitV3 runs/E2_full_ent_seed*_splitV3 \
      --out audit/P2.2
"""
import argparse
import itertools
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mobilefcmvitv3.scripts.predict import list_images  # noqa: E402
from mobilefcmvitv3.scripts.train import build_model  # noqa: E402
from mobilefcmvitv3.utils.augmentation import build_val_transform, norm_stats  # noqa: E402


DEV = "cuda" if torch.cuda.is_available() else "cpu"


def macro_f1(y, p, k):
    f = []
    for c in range(k):
        tp = ((p == c) & (y == c)).sum(); fp = ((p == c) & (y != c)).sum(); fn = ((p != c) & (y == c)).sum()
        f.append(2 * tp / max(2 * tp + fp + fn, 1))
    return float(np.mean(f))


CKPT, WEIGHTS = 'model_best.pth.tar', None    # protocol v2: --ckpt last.pth.tar --weights raw


def load(run):
    ck = torch.load(os.path.join(run, 'checkpoints', CKPT), map_location='cpu', weights_only=False)
    cfg = ck['cfg']
    which = WEIGHTS or ck.get('selected_weights', 'raw')
    sd = ck['ema_state_dict'] if which == 'ema' else ck['state_dict']
    m = build_model(cfg)
    m.load_state_dict({k.replace('module.', ''): v for k, v in sd.items()}, strict=True)
    return m.to(DEV).eval(), cfg, which


@torch.no_grad()
def analyse(run, data_dir, fig_dir, n_fig=6):
    if data_dir == 'FOLD':     # protocol v2: each run is scored on its own fold's held-out images
        data_dir = 'datasets/BUSI_split_v3_kfold/fold' + run.split('_fold')[1].split('_')[0]
    model, cfg, which = load(run)
    if not getattr(model, 'use_fcm', True):
        return None
    classes, items = list_images(os.path.join(data_dir, 'validation'))
    mean, std = norm_stats(cfg)
    tf = build_val_transform(img_size=224, mean=mean, std=std)
    K = model.clustering.K

    cap = {}
    h1 = model.clustering.register_forward_hook(lambda m, i, o: cap.__setitem__('U', o[0]))
    h2 = model.fcm_fusion.proj.register_forward_hook(lambda m, i, o: cap.__setitem__('g', torch.sigmoid(o)))
    Us, gs, logits, ys = [], [], [], []
    for i in range(0, len(items), 32):
        b = items[i:i + 32]
        x = torch.stack([tf(Image.open(p).convert('RGB')) for _, p, _ in b]).to(DEV)
        out = model(x)[0]
        Us.append(cap['U'].float().cpu()); gs.append(cap['g'].float().cpu()); logits.append(out.float().cpu())
        ys += [y for _, _, y in b]
    h1.remove(); h2.remove()
    U = torch.cat(Us)            # (N, K, h, w)
    g = torch.cat(gs)            # (N, C, h, w)
    y = np.array(ys)
    pred = torch.cat(logits).argmax(1).numpy()

    # constant-membership probe: replace U by its dataset-mean map, rerun the head on cached features
    Ubar = U.mean(0, keepdim=True)
    feats = []
    hf = model.conv_1x1_exp.register_forward_hook(lambda m, i, o: feats.append(o.float()))
    for i in range(0, len(items), 32):
        b = items[i:i + 32]
        model(torch.stack([tf(Image.open(p).convert('RGB')) for _, p, _ in b]).to(DEV))
    hf.remove()
    F_ = torch.cat(feats)
    fused = model.fcm_fusion(F_, Ubar.to(DEV).expand(F_.shape[0], -1, -1, -1))
    pred_const = model.classifier(fused).argmax(1).cpu().numpy()

    C = torch.nn.functional.normalize(model.clustering.centers.float(), dim=-1).cpu()
    cos = (C @ C.T).numpy()
    off = cos[~np.eye(K, dtype=bool)]
    Uf = U.permute(0, 2, 3, 1).reshape(-1, K)
    ent = (-(Uf * torch.log(Uf + 1e-8)).sum(1) / np.log(K))
    usage = U.mean((0, 2, 3)).numpy()
    by_class = {classes[c]: U[torch.from_numpy(y == c)].mean((0, 2, 3)).numpy().round(4).tolist()
                for c in range(len(classes))}
    res = {
        'run': os.path.basename(run.rstrip('/')), 'selected_weights': which, 'K': K,
        'tau': cfg.get('tau'), 'membership': cfg.get('membership'), 'normalize_feat': cfg.get('normalize_feat', True),
        'lambda_entropy': cfg.get('lambda_entropy'), 'n_val_images': len(items),
        'center_cosine_offdiag_mean': float(off.mean()), 'center_cosine_offdiag_max': float(off.max()),
        'center_cosine_matrix': cos.round(4).tolist(),
        'membership_norm_entropy_mean': float(ent.mean()), 'membership_max_mean': float(Uf.max(1).values.mean()),
        'membership_within_image_spatial_std': float(U.std((2, 3)).mean()),
        'membership_across_image_std': float(U.mean((2, 3)).std(0).mean()),
        'cluster_usage': usage.round(4).tolist(), 'cluster_usage_by_true_class': by_class,
        'gate_mean': float(g.mean()), 'gate_within_image_spatial_std': float(g.std((2, 3)).mean()),
        'gate_across_image_std': float(g.mean((2, 3)).std(0).mean()),
        'val_macro_f1': macro_f1(y, pred, len(classes)),
        'val_macro_f1_constant_membership': macro_f1(y, pred_const, len(classes)),
        'pred_changed_by_constant_membership': float((pred != pred_const).mean()),
    }
    res['delta_macro_f1_constant_membership'] = res['val_macro_f1_constant_membership'] - res['val_macro_f1']

    # figure: membership maps for a fixed, class-balanced set of validation images
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    idx = [int(np.where(y == c)[0][j]) for j in range(n_fig // len(classes)) for c in range(len(classes))]
    fig, ax = plt.subplots(len(idx), K + 1, figsize=(2.2 * (K + 1), 2.2 * len(idx)))
    for r, i in enumerate(idx):
        ax[r, 0].imshow(Image.open(items[i][1]).convert('L').resize((224, 224)), cmap='gray')
        ax[r, 0].set_title(items[i][0].split('/')[0], fontsize=8)
        for k in range(K):
            ax[r, k + 1].imshow(U[i, k].numpy(), vmin=0, vmax=1, cmap='viridis')
            ax[r, k + 1].set_title(f'U{k} mean {U[i, k].mean():.2f}', fontsize=8)
    for a in ax.flat:
        a.axis('off')
    fig.suptitle(f"{res['run']} (validation; membership 0–1)", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, f"membership_{res['run']}.png"), dpi=110)
    plt.close(fig)
    return res


def matched_usage_dispersion(results):
    """Cluster order is arbitrary per seed: match each seed's per-class usage profile to the first seed."""
    if len(results) < 2:
        return None
    prof = [np.array([r['cluster_usage_by_true_class'][c] for c in sorted(r['cluster_usage_by_true_class'])]).T
            for r in results]                                  # (K, n_classes)
    ref = prof[0]
    aligned = [ref]
    for P in prof[1:]:
        cost = ((ref[:, None, :] - P[None, :, :]) ** 2).sum(-1)
        _, col = linear_sum_assignment(cost)
        aligned.append(P[col])
    A = np.stack(aligned)                                       # (seeds, K, classes)
    return {'aligned_usage_by_class_mean': A.mean(0).round(4).tolist(),
            'aligned_usage_by_class_sd': A.std(0, ddof=1).round(4).tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', nargs='+', required=True)
    ap.add_argument('--data_dir', default='datasets/BUSI_split_v3')
    ap.add_argument('--out', default='audit/P2.2')
    ap.add_argument('--ckpt', default='model_best.pth.tar', help='v2: last.pth.tar')
    ap.add_argument('--weights', default=None, choices=[None, 'raw', 'ema'], help='v2: raw')
    a = ap.parse_args()
    global CKPT, WEIGHTS
    CKPT, WEIGHTS = a.ckpt, a.weights
    assert 'test' not in Path(a.data_dir).parts   # 'FOLD' = per-run fold directory (v2)
    fig_dir = os.path.join(a.out, 'figures')
    os.makedirs(fig_dir, exist_ok=True)
    torch.backends.cudnn.benchmark = False
    per_run = []
    for r in sorted(a.runs):
        if not os.path.exists(os.path.join(r, 'checkpoints/best.txt')):
            print(f'skip {r}: not finished'); continue
        res = analyse(r, a.data_dir, fig_dir)
        if res:
            per_run.append(res)
            print(json.dumps({k: v for k, v in res.items() if not isinstance(v, (list, dict))}))
    arms = {}
    for res in per_run:
        arms.setdefault(res['run'].split('_fold')[0].split('_seed')[0], []).append(res)
    summary = {}
    keys = ['center_cosine_offdiag_mean', 'membership_norm_entropy_mean', 'membership_max_mean',
            'membership_within_image_spatial_std', 'gate_within_image_spatial_std', 'gate_across_image_std',
            'val_macro_f1', 'delta_macro_f1_constant_membership', 'pred_changed_by_constant_membership']
    for arm, rs in arms.items():
        summary[arm] = {'n_seeds': len(rs), 'seeds': [r['run'] for r in rs]}
        for k in keys:
            v = np.array([r[k] for r in rs])
            summary[arm][k] = {'mean': float(v.mean()), 'sd': float(v.std(ddof=1)) if len(v) > 1 else None,
                               'per_seed': v.round(4).tolist()}
        summary[arm]['cross_seed_cluster_profiles'] = matched_usage_dispersion(rs)
    json.dump({'per_run': per_run, 'per_arm': summary,
               'note': 'validation images only; softmax membership on L2-normalised features with tau=1 '
                       'bounds squared distances to [0,4], so max membership ratio between clusters is e^4'},
              open(os.path.join(a.out, 'fcm_behaviour.json'), 'w'), indent=1)
    print(json.dumps({a_: {k: v for k, v in s.items() if k in keys} for a_, s in summary.items()}, indent=1))


if __name__ == '__main__':
    main()
