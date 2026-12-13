"""
Protocol v4 trainer: context suppression (strategy 2 mitigation) x knowledge distillation (strategy 4).

One run = (arm, fold, seed). fold = ALL (train on all 4 sites; fresh external test = BUS-CoT) or a
held-out site name (LOSO, secondary; splits identical to v3). Fixed epochs, final raw weights.

Arms (protocol/v4/arms_v4.yaml):
  T_convnext   teacher: timm convnext_base.fb_in22k_ft_in1k (ImageNet normalisation inside the wrapper)
  S_base       student MobileViTv3-S + 1x1 lesion head (mask loss), full-image inference
  S_ctx        S_base + context-suppression augmentation (train) + own-map context suppression (inference)
  S_kd         S_base + distillation from the teacher of the same (fold, seed)
  S_kd_ctx     both
Context suppression (train, prob ctx_prob, lesion images only): outside the lesion mask dilated by
11 px (5 % of 224) is replaced by its per-channel mean (= condition D of the strategy-2 audit).
Context suppression (inference, ctx arms; also reported for non-ctx students as a secondary mode):
the student's own lesion map (sigmoid of seg head, bilinear to 224) > 0.5, dilated 11 px; if no pixel
exceeds 0.5 the image is kept whole ("no lesion found"). Then the masked image is classified.
KD: loss = (1 - a) * task + a * T^2 * KL(teacher_T || student_T), a = 0.5, T = 2, teacher in eval mode
on the same (augmented, mixed) batch. The mask loss is added unchanged.

Usage: python protocol/v4/train_v4.py --arm S_kd_ctx --fold ALL --seed 11 [--epochs 1 --limit 64]
"""
import argparse
import csv
import json
import os
import random
import socket
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from mobilefcmvitv3.scripts.train import build_model, _atomic_save, _sha256  # noqa: E402
from mobilefcmvitv3.utils.class_imbalance import build_loss_fn  # noqa: E402
from protocol.v3.train_v3 import SiteDataset, mix_batch, mask_loss, lesion_target  # noqa: E402

BASE, ARMS = 'protocol/v4/base_v4.yaml', 'protocol/v4/arms_v4.yaml'
DIL = 11


class TeacherNet(nn.Module):
    def __init__(self, name, num_classes=3, pretrained=True, dropout=0.2):
        super().__init__()
        import timm
        self.net = timm.create_model(name, pretrained=pretrained, num_classes=num_classes, drop_rate=dropout)
        self.register_buffer('mean', torch.tensor(self.net.pretrained_cfg['mean']).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor(self.net.pretrained_cfg['std']).view(1, 3, 1, 1))
        self.use_fcm, self.seg_head = False, None

    def forward(self, x):                      # x: raw [0, 1] RGB, as the student receives
        return self.net((x - self.mean) / self.std), None, None


def make_model(cfg, pretrained=True):
    if cfg.get('teacher_name'):
        return TeacherNet(cfg['teacher_name'], pretrained=pretrained, dropout=cfg.get('dropout', 0.2))
    m = build_model(cfg)
    if pretrained:
        m.load_pretrained(cfg['pretrained_weights'])
    return m


def dilate(region):                            # region: (B,1,H,W) bool -> dilated by DIL px (square)
    return F.max_pool2d(region.float(), 2 * DIL + 1, stride=1, padding=DIL) > 0


def suppress(x, keep):
    """Replace pixels outside `keep` by the per-image, per-channel mean of the outside pixels."""
    out = (~keep).float()
    mu = (x * out).sum((2, 3), keepdim=True) / out.sum((2, 3), keepdim=True).clamp(min=1)
    return torch.where(keep, x, mu.expand_as(x))


@torch.no_grad()
def own_map_keep(model, x, amp):
    with amp():
        model(x)
    p = torch.sigmoid(F.interpolate(model.last_seg_logit.float(), size=x.shape[-2:], mode='bilinear', align_corners=False))
    region = p > 0.5
    found = region.flatten(1).any(1)
    keep = dilate(region)
    keep[~found] = True                        # no lesion found: keep the whole image
    return keep, found, region.float().mean((1, 2, 3))


@torch.no_grad()
def predict(model, rows, cfg, out_csv, amp, mode):
    model.eval()
    dl = DataLoader(SiteDataset(rows, False, cfg), batch_size=64, shuffle=False, num_workers=cfg['workers'], pin_memory=True)
    recs = []
    for x, msk, y, idx in dl:
        x = x.cuda(non_blocking=True)
        found = area = None
        if mode == 'ctx':
            keep, found, area = own_map_keep(model, x, amp)
            x = suppress(x, keep)
        with amp():
            logits = model(x)[0].float()
        p = torch.softmax(logits, 1).cpu().numpy()
        for k, j in enumerate(idx.tolist()):
            r = rows[j]
            recs.append({'image': r['image'], 'site': r['site'], 'patient': r['patient'], 'label': r['label'],
                         **{f'logit_{c}': float(logits[k, c]) for c in range(3)},
                         **{f'prob_{c}': float(p[k, c]) for c in range(3)},
                         'lesion_found': '' if found is None else int(found[k]),
                         'map_area': '' if area is None else float(area[k])})
    with open(out_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(recs[0]))
        w.writeheader(); w.writerows(recs)
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', required=True)
    ap.add_argument('--fold', required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--runs_dir', default='runs_v4')
    ap.add_argument('--epochs', type=int, default=None, help='smoke tests only')
    ap.add_argument('--limit', type=int, default=0, help='smoke tests only')
    a = ap.parse_args()
    os.chdir(ROOT)
    cfg = yaml.safe_load(open(BASE))
    cfg.update(yaml.safe_load(open(ARMS))['arms'][a.arm] or {})
    if a.epochs:
        cfg['epochs'] = a.epochs
    cfg.update(seed=a.seed, arm=a.arm, fold=a.fold)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
    torch.backends.cudnn.benchmark = False
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)

    run = Path(a.runs_dir) / f'{a.arm}_{a.fold}_seed{a.seed:02d}'
    (run / 'predictions').mkdir(parents=True, exist_ok=True)
    if (run / 'DONE').exists():
        print(f'{run}: already done'); return
    for k in ('manifest', 'splits'):
        assert _sha256(cfg[k]) == cfg[k + '_sha256'], f'{k} hash mismatch'
    man = {r['image']: r for r in csv.DictReader(open(cfg['manifest']))}
    for r in man.values():
        r['label'] = int(r['label'])
    fold = json.load(open(cfg['splits']))['folds'][a.fold]
    rows = {k: [man[i] for i in v] for k, v in fold.items()}
    if a.limit:
        rows = {k: v[::max(1, len(v) // a.limit)][:a.limit] for k, v in rows.items()}

    model = make_model(cfg).cuda()
    teacher = None
    if cfg.get('kd_alpha', 0) > 0:
        tdir = Path(a.runs_dir) / f"{cfg['kd_teacher_arm']}_{a.fold}_seed{a.seed:02d}"
        assert (tdir / 'DONE').exists(), f'teacher {tdir} not finished'
        tck = torch.load(tdir / 'last.pth.tar', map_location='cpu', weights_only=False)
        teacher = make_model(tck['cfg'], pretrained=False)
        teacher.load_state_dict(tck['state_dict'], strict=True)
        teacher = teacher.cuda().eval()
        for p_ in teacher.parameters():
            p_.requires_grad_(False)

    g = torch.Generator(); g.manual_seed(a.seed)
    dl_train = DataLoader(SiteDataset(rows['source_train'], True, cfg), batch_size=cfg['batch_size'], shuffle=True,
                          generator=g, worker_init_fn=lambda w: (np.random.seed(a.seed * 1000 + w), random.seed(a.seed * 1000 + w)),
                          num_workers=cfg['workers'], pin_memory=True, drop_last=True, persistent_workers=True)
    counts = np.bincount([r['label'] for r in rows['source_train']], minlength=3)
    cw = (counts.sum() / (3 * counts)).tolist()
    loss_fn = build_loss_fn(smoothing=cfg['smoothing'], mixup_active=True, use_class_weights=True, num_classes=3, class_weights=cw)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], betas=tuple(cfg['opt_betas']), eps=cfg['opt_eps'],
                            weight_decay=cfg['weight_decay'])
    from timm.scheduler import CosineLRScheduler
    sched = CosineLRScheduler(opt, t_initial=cfg['epochs'], lr_min=cfg['min_lr'], warmup_lr_init=cfg['warmup_lr'],
                              warmup_t=cfg['warmup_epochs'], cycle_limit=1, t_in_epochs=True)
    amp = partial(torch.amp.autocast, 'cuda')
    scaler = torch.amp.GradScaler('cuda')

    start, restarts, last = 0, 0, run / 'last.pth.tar'
    if last.exists():
        ck = torch.load(last, map_location='cpu', weights_only=False)
        model.load_state_dict(ck['state_dict']); opt.load_state_dict(ck['optimizer']); scaler.load_state_dict(ck['scaler'])
        start, restarts = ck['epoch'] + 1, ck.get('restarts', 0) + 1
    json.dump({'host': socket.gethostname(), 'gpu': torch.cuda.get_device_name(0), 'slurm_job': os.environ.get('SLURM_JOB_ID'),
               'cfg': cfg, 'n': {k: len(v) for k, v in rows.items()}, 'class_weights': cw, 'restart': restarts,
               'started': time.strftime('%FT%T')},
              open(run / f'run_info{"_restart%d" % restarts if restarts else ""}.json', 'w'), indent=1, default=str)

    sm, lam_mask, ctx_p = cfg['smoothing'], cfg.get('lambda_mask', 0.0), cfg.get('ctx_prob', 0.0)
    alpha, T = cfg.get('kd_alpha', 0.0), cfg.get('kd_T', 2.0)
    log = open(run / 'train_log.jsonl', 'a')
    for ep in range(start, cfg['epochs']):
        sched.step(ep)
        model.train()
        tot, nb, t0 = {'task': 0.0, 'mask': 0.0, 'kd': 0.0}, 0, time.time()
        for x, m, y, _ in dl_train:
            x, m, y = x.cuda(non_blocking=True), m.cuda(non_blocking=True), y.cuda(non_blocking=True)
            if ctx_p > 0:       # context suppression on lesion images, before mixing
                sel = (torch.rand(len(y), device=y.device) < ctx_p) & (y != 2) & (m.flatten(1).amax(1) > 0.5)
                if sel.any():
                    keep = dilate(m > 0.5)
                    x = torch.where(sel.view(-1, 1, 1, 1), suppress(x, keep), x)
            yt = torch.full((len(y), 3), sm / 3, device=y.device).scatter_(1, y[:, None], 1 - sm + sm / 3)
            x, yt, m = mix_batch(x, yt, m, cfg)
            with amp():
                logits = model(x)[0]
                task = loss_fn(logits, yt)
            loss, parts = task, {'task': task}
            if teacher is not None:
                with torch.no_grad(), amp():
                    tl = teacher(x)[0]
                kd = F.kl_div(F.log_softmax(logits.float() / T, 1), F.softmax(tl.float() / T, 1), reduction='batchmean') * T * T
                loss = (1 - alpha) * task + alpha * kd; parts['kd'] = kd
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
        rec = {'epoch': ep, 'lr': opt.param_groups[0]['lr'], 'sec': round(time.time() - t0, 1), **{k: v / max(nb, 1) for k, v in tot.items()}}
        log.write(json.dumps(rec) + '\n'); log.flush(); print(json.dumps(rec), flush=True)
        _atomic_save({'epoch': ep, 'state_dict': model.state_dict(), 'optimizer': opt.state_dict(), 'scaler': scaler.state_dict(),
                      'cfg': cfg, 'restarts': restarts}, last)

    modes = ['full'] + (['ctx'] if getattr(model, 'seg_head', None) is not None else [])
    res = {}
    for split in ('source_val', 'target_calib', 'target_eval'):
        for mode in modes:
            recs = predict(model, rows[split], cfg, run / 'predictions' / f'{split}_{mode}.csv', amp, mode)
            res[f'{split}_{mode}'] = {'n': len(recs), 'acc': float(np.mean([np.argmax([r[f'prob_{c}'] for c in range(3)]) == r['label'] for r in recs]))}
            if mode == 'ctx':
                res[f'{split}_{mode}']['lesion_found_frac'] = float(np.mean([r['lesion_found'] for r in recs]))
    json.dump(res, open(run / 'final.json', 'w'), indent=1)
    print(json.dumps(res, indent=1))
    (run / 'DONE').write_text(time.strftime('%FT%T') + '\n')


if __name__ == '__main__':
    main()
