"""
Protocol v3 trainer: multi-site, leave-one-site-out (LOSO), optional lesion-mask supervision.

One run = (arm, held-out site, seed). Trains on the other three sites' `source_train` images for a
fixed number of epochs and keeps the FINAL raw weights (no checkpoint selection). Then writes
predictions (logits + probabilities) for
    source_val    other sites, held-out patients   -> used for temperature/threshold (strategy 5)
    target_calib  held-out site, 20 % of patients  -> used only for site-specific threshold (strategy 5)
    target_eval   held-out site, 80 % of patients  -> ALL reported held-out metrics
and, for FCM arms, a mechanism record on target_eval (same definitions as scripts/analyze_fcm.py).

Losses (weights from protocol/v3/arms_v3.yaml; 0 = off):
    task       weighted soft-target CE (class weights from source_train; label smoothing; mixup/cutmix)
    clust      FCM compactness (as v1/v2)
    div        center diversity: mean squared off-diagonal cosine between L2-normalised centers
    mask       lesion alignment: BCE(U_0, lesion fraction per feature cell)   [FCM arms]
               or BCE-with-logits(seg_head, lesion fraction)                   [aux_seg_head arm]

Usage: python protocol/v3/train_v3.py --arm V3_mgfcm --held BUSI --seed 11 [--epochs 1 --limit 64]
"""
import argparse
import csv
import json
import os
import random
import socket
import subprocess
import sys
import time
from contextlib import suppress
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
import torchvision.transforms.functional as TF
import yaml
from PIL import Image
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from mobilefcmvitv3.scripts.train import build_model, _atomic_save, _sha256  # noqa: E402
from mobilefcmvitv3.utils.augmentation import norm_stats  # noqa: E402
from mobilefcmvitv3.utils.class_imbalance import build_loss_fn  # noqa: E402

IMG = 224
BASE = 'protocol/v3/base_v3.yaml'
ARMS = 'protocol/v3/arms_v3.yaml'


# ── data ──────────────────────────────────────────────────────────────────────

def load_mask(paths, size):
    m = np.zeros(size[::-1], dtype=bool)
    for p in filter(None, paths.split(';')):
        im = Image.open(p)
        if im.size != size:
            im = im.resize(size, Image.NEAREST)
        a = np.array(im.convert('RGBA') if im.mode in ('RGB', 'RGBA', 'P') else im.convert('L'))
        m |= (a[..., :3].max(-1) > 0) if a.ndim == 3 else (a > 0)
    return Image.fromarray((m * 255).astype(np.uint8), 'L')


class SiteDataset(Dataset):
    def __init__(self, rows, train, cfg):
        self.rows, self.train, self.cfg = rows, train, cfg
        self.mean, self.std = norm_stats(cfg)
        cj = cfg.get('color_jitter', 0.4)
        self.jitter = T.ColorJitter(brightness=cj, contrast=cj)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        img = Image.open(r['image']).convert('RGB')
        msk = load_mask(r['masks'], img.size)
        if self.train:
            t, l, h, w = T.RandomResizedCrop.get_params(img, self.cfg['scale'], self.cfg['ratio'])
            img = TF.resized_crop(img, t, l, h, w, [IMG, IMG], T.InterpolationMode.BICUBIC)
            msk = TF.resized_crop(msk, t, l, h, w, [IMG, IMG], T.InterpolationMode.BILINEAR)
            if random.random() < self.cfg.get('hflip', 0.5):
                img, msk = TF.hflip(img), TF.hflip(msk)
            if random.random() < self.cfg.get('vflip', 0.0):
                img, msk = TF.vflip(img), TF.vflip(msk)
            img = self.jitter(img)
        else:   # identical to build_val_transform: resize 256 (bicubic), centre crop 224
            rs = int(IMG / 0.875)
            img = TF.center_crop(TF.resize(img, rs, T.InterpolationMode.BICUBIC), IMG)
            msk = TF.center_crop(TF.resize(msk, rs, T.InterpolationMode.BILINEAR), IMG)
        x = TF.normalize(TF.to_tensor(img), self.mean, self.std)
        return x, TF.to_tensor(msk), r['label'], i


def mix_batch(x, y, m, cfg):
    """timm-style batch Mixup/CutMix applied identically to images, soft targets and masks."""
    if np.random.rand() >= cfg.get('mixup_prob', 0.3):
        return x, y, m
    if np.random.rand() < cfg.get('mixup_switch_prob', 0.5):
        lam = np.random.beta(cfg['cutmix'], cfg['cutmix'])
        H, W = x.shape[-2:]
        cut = np.sqrt(1 - lam)
        ch, cw = int(H * cut), int(W * cut)
        cy, cx = np.random.randint(H), np.random.randint(W)
        y1, y2, x1, x2 = np.clip(cy - ch // 2, 0, H), np.clip(cy + ch // 2, 0, H), np.clip(cx - cw // 2, 0, W), np.clip(cx + cw // 2, 0, W)
        x, m = x.clone(), m.clone()
        x[:, :, y1:y2, x1:x2] = x.flip(0)[:, :, y1:y2, x1:x2]
        m[:, :, y1:y2, x1:x2] = m.flip(0)[:, :, y1:y2, x1:x2]
        lam = 1 - (y2 - y1) * (x2 - x1) / (H * W)
    else:
        lam = float(np.random.beta(cfg['mixup'], cfg['mixup']))
        x = x * lam + x.flip(0) * (1 - lam)
        m = m * lam + m.flip(0) * (1 - lam)
    return x, y * lam + y.flip(0) * (1 - lam), m


# ── losses ────────────────────────────────────────────────────────────────────

def diversity_loss(model):
    C = F.normalize(model.clustering.centers.float(), dim=-1)
    cos = C @ C.T
    K = C.shape[0]
    return (cos[~torch.eye(K, dtype=torch.bool, device=C.device)] ** 2).mean()


def lesion_target(m, hw):
    return F.adaptive_avg_pool2d(m.float(), hw).clamp(0, 1)          # lesion fraction per feature cell


def mask_loss(model, m):
    if model.seg_head is not None:
        z = model.last_seg_logit.float()
        return F.binary_cross_entropy_with_logits(z, lesion_target(m, z.shape[-2:]))
    U0 = model.last_membership[:, :1].float().clamp(1e-6, 1 - 1e-6)
    return F.binary_cross_entropy(U0, lesion_target(m, U0.shape[-2:]))


# ── evaluation ────────────────────────────────────────────────────────────────

@torch.no_grad()
def predict(model, loader, rows, out_csv, amp_autocast):
    model.eval()
    recs, cache = [], {'feat': [], 'U': [], 'g': [], 'mask': [], 'logits': []}
    hooks = []
    if model.use_fcm:
        hooks.append(model.conv_1x1_exp.register_forward_hook(lambda mod, i, o: cache['feat'].append(o.float().cpu())))
        hooks.append(model.fcm_fusion.proj.register_forward_hook(lambda mod, i, o: cache['g'].append(torch.sigmoid(o.float()).cpu())))
    for x, msk, y, idx in loader:
        with amp_autocast():
            logits = model(x.cuda(non_blocking=True))[0].float()
        cache['logits'].append(logits.cpu())
        if model.use_fcm:
            cache['U'].append(model.last_membership.float().cpu())
            cache['mask'].append(msk)
        p = torch.softmax(logits, 1).cpu().numpy()
        for k, j in enumerate(idx.tolist()):
            r = rows[j]
            recs.append({'image': r['image'], 'site': r['site'], 'patient': r['patient'], 'label': r['label'],
                         **{f'logit_{c}': float(logits[k, c]) for c in range(3)},
                         **{f'prob_{c}': float(p[k, c]) for c in range(3)}})
    for h in hooks:
        h.remove()
    with open(out_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(recs[0]))
        w.writeheader()
        w.writerows(recs)
    return recs, cache


@torch.no_grad()
def mechanism(model, cache, recs):
    """Same quantities as scripts/analyze_fcm.py, on target_eval, plus lesion alignment of U_0."""
    U, g, Fe = torch.cat(cache['U']), torch.cat(cache['g']), torch.cat(cache['feat'])
    pred = torch.cat(cache['logits']).argmax(1)
    Ubar = U.mean(0, keepdim=True)
    pc = []
    for i in range(0, len(Fe), 64):
        f = Fe[i:i + 64].cuda()
        pc.append(model.classifier(model.fcm_fusion(f, Ubar.cuda().expand(len(f), -1, -1, -1))).argmax(1).cpu())
    pred_const = torch.cat(pc)
    C = F.normalize(model.clustering.centers.float(), dim=-1).cpu()
    cos = (C @ C.T).numpy()
    off = cos[~np.eye(len(cos), dtype=bool)]
    tgt = lesion_target(torch.cat(cache['mask']), U.shape[-2:])
    lab = np.array([r['label'] for r in recs])
    lesion = torch.from_numpy(lab != 2)
    u0, t = U[:, 0][lesion].flatten().numpy(), (tgt[:, 0][lesion].flatten() > 0.5).numpy()
    from sklearn.metrics import roc_auc_score
    auc = float(roc_auc_score(t, u0)) if 0 < t.sum() < len(t) else None
    inter = (U[:, 0] * tgt[:, 0]).sum((1, 2))
    dice = (2 * inter / (U[:, 0].sum((1, 2)) + tgt[:, 0].sum((1, 2)) + 1e-6))[lesion]
    return {
        'n_images': len(recs),
        'gate_mean': float(g.mean()), 'gate_within_image_spatial_std': float(g.std((2, 3)).mean()),
        'gate_across_image_std': float(g.mean((2, 3)).std(0).mean()),
        'pred_changed_by_constant_membership': float((pred != pred_const).float().mean()),
        'center_cosine_offdiag_max_abs': float(np.abs(off).max()), 'center_cosine_matrix': cos.round(4).tolist(),
        'membership_within_image_spatial_std': float(U.std((2, 3)).mean()),
        'U0_lesion_pixel_auc': auc, 'U0_soft_dice_lesion_images': float(dice.mean()),
        'proj_weight_absmax': float(model.fcm_fusion.proj.weight.abs().max()),
    }


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', required=True)
    ap.add_argument('--held', required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--runs_dir', default='runs_v3')
    ap.add_argument('--epochs', type=int, default=None, help='smoke tests only')
    ap.add_argument('--limit', type=int, default=0, help='smoke tests only: images per split')
    a = ap.parse_args()
    os.chdir(ROOT)
    cfg = yaml.safe_load(open(BASE))
    arms = yaml.safe_load(open(ARMS))['arms']
    cfg.update(arms[a.arm] or {})
    if a.epochs:
        cfg['epochs'] = a.epochs
    cfg.update(seed=a.seed, arm=a.arm, held_out_site=a.held)

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
    torch.backends.cudnn.benchmark = False
    if cfg.get('deterministic'):
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)

    run = Path(a.runs_dir) / f'{a.arm}_{a.held}_seed{a.seed:02d}'
    (run / 'predictions').mkdir(parents=True, exist_ok=True)
    if (run / 'DONE').exists():
        print(f'{run}: already done'); return

    for k in ('manifest', 'splits'):
        got = _sha256(cfg[k])
        assert got == cfg[k + '_sha256'], f'{k} hash {got} != locked {cfg[k + "_sha256"]}'
    man = {r['image']: r for r in csv.DictReader(open(cfg['manifest']))}
    for r in man.values():
        r['label'] = int(r['label'])
    fold = json.load(open(cfg['splits']))['folds'][a.held]
    rows = {k: [man[i] for i in v] for k, v in fold.items()}
    if a.limit:
        rows = {k: v[::max(1, len(v) // a.limit)][:a.limit] for k, v in rows.items()}

    model = build_model(cfg)
    model.load_pretrained(cfg['pretrained_weights'])
    model = model.cuda()

    g = torch.Generator(); g.manual_seed(a.seed)
    dl_train = DataLoader(SiteDataset(rows['source_train'], True, cfg), batch_size=cfg['batch_size'], shuffle=True,
                          generator=g, worker_init_fn=lambda w: (np.random.seed(a.seed * 1000 + w), random.seed(a.seed * 1000 + w)),
                          num_workers=cfg['workers'], pin_memory=True, drop_last=True, persistent_workers=True)
    counts = np.bincount([r['label'] for r in rows['source_train']], minlength=3)
    cw = (counts.sum() / (3 * counts)).tolist()
    loss_fn = build_loss_fn(smoothing=cfg['smoothing'], mixup_active=True, use_class_weights=True,
                            num_classes=3, class_weights=cw)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], betas=tuple(cfg['opt_betas']), eps=cfg['opt_eps'],
                            weight_decay=cfg['weight_decay'])
    from timm.scheduler import CosineLRScheduler
    sched = CosineLRScheduler(opt, t_initial=cfg['epochs'], lr_min=cfg['min_lr'], warmup_lr_init=cfg['warmup_lr'],
                              warmup_t=cfg['warmup_epochs'], cycle_limit=1, t_in_epochs=True)
    amp_autocast = partial(torch.amp.autocast, 'cuda') if cfg.get('amp', True) else suppress
    scaler = torch.amp.GradScaler('cuda') if cfg.get('amp', True) else None

    start, last = 0, run / 'last.pth.tar'
    restarts = 0
    if last.exists():
        ck = torch.load(last, map_location='cpu', weights_only=False)
        model.load_state_dict(ck['state_dict']); opt.load_state_dict(ck['optimizer'])
        if scaler is not None and ck.get('scaler'):
            scaler.load_state_dict(ck['scaler'])
        start, restarts = ck['epoch'] + 1, ck.get('restarts', 0) + 1
        print(f'resumed at epoch {start} (restart {restarts})')
    info = {'host': socket.gethostname(), 'gpu': torch.cuda.get_device_name(0), 'slurm_job': os.environ.get('SLURM_JOB_ID'),
            'git_commit': subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip(),
            'cfg': cfg, 'n': {k: len(v) for k, v in rows.items()}, 'train_class_counts': counts.tolist(),
            'class_weights': cw, 'torch': torch.__version__, 'restart': restarts, 'started': time.strftime('%FT%T')}
    json.dump(info, open(run / f'run_info{"_restart%d" % restarts if restarts else ""}.json', 'w'), indent=1, default=str)

    n_cls, sm = 3, cfg['smoothing']
    lam_clust, lam_div, lam_mask = cfg.get('lambda_clust', 0.1), cfg.get('lambda_div', 0.0), cfg.get('lambda_mask', 0.0)
    log = open(run / 'train_log.jsonl', 'a')
    for ep in range(start, cfg['epochs']):
        sched.step(ep)
        model.train()
        tot = {'task': 0.0, 'clust': 0.0, 'div': 0.0, 'mask': 0.0}
        nb, t0 = 0, time.time()
        for x, m, y, _ in dl_train:
            x, m, y = x.cuda(non_blocking=True), m.cuda(non_blocking=True), y.cuda(non_blocking=True)
            yt = torch.full((len(y), n_cls), sm / n_cls, device=y.device).scatter_(1, y[:, None], 1 - sm + sm / n_cls)
            x, yt, m = mix_batch(x, yt, m, cfg)
            with amp_autocast():
                logits, c_loss, _ = model(x)
                task = loss_fn(logits, yt)
            loss = task
            parts = {'task': task}
            if c_loss is not None and lam_clust:
                loss = loss + lam_clust * c_loss.float(); parts['clust'] = c_loss
            if lam_div:
                d = diversity_loss(model); loss = loss + lam_div * d; parts['div'] = d
            if lam_mask:
                ml = mask_loss(model, m); loss = loss + lam_mask * ml; parts['mask'] = ml
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), cfg['clip_grad'])
            scaler.step(opt); scaler.update()
            for k, v in parts.items():
                tot[k] += float(v)
            nb += 1
        rec = {'epoch': ep, 'lr': opt.param_groups[0]['lr'], 'sec': round(time.time() - t0, 1),
               **{k: v / max(nb, 1) for k, v in tot.items()}}
        log.write(json.dumps(rec) + '\n'); log.flush()
        print(json.dumps(rec), flush=True)
        _atomic_save({'epoch': ep, 'state_dict': model.state_dict(), 'optimizer': opt.state_dict(),
                      'scaler': scaler.state_dict() if scaler else None, 'cfg': cfg, 'restarts': restarts}, last)

    # final raw weights -> predictions
    res = {}
    for split in ('source_val', 'target_calib', 'target_eval'):
        dl = DataLoader(SiteDataset(rows[split], False, cfg), batch_size=64, shuffle=False,
                        num_workers=cfg['workers'], pin_memory=True)
        recs, cache = predict(model, dl, rows[split], run / 'predictions' / f'{split}.csv', amp_autocast)
        acc = float(np.mean([np.argmax([r[f'prob_{c}'] for c in range(3)]) == r['label'] for r in recs]))
        res[split] = {'n': len(recs), 'acc': acc}
        if split == 'target_eval' and model.use_fcm:
            res['mechanism_target_eval'] = mechanism(model, cache, recs)
    json.dump(res, open(run / 'final.json', 'w'), indent=1)
    print(json.dumps(res, indent=1))
    (run / 'DONE').write_text(time.strftime('%FT%T') + '\n')


if __name__ == '__main__':
    main()
