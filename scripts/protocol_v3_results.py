"""Protocol v3 analysis (pre-registered in protocol/v3/Protocol_v3.md §5). numpy only.

Reads runs_v3/<ARM>_<SITE>_seed<NN>/predictions/{source_val,target_calib,target_eval}.csv and
final.json; writes results/protocol_v3/{results.json,SUMMARY.md}.

Score: s = P(malignant) after temperature scaling (T fit on source_val by NLL; AUC is unaffected by T).
Per run, on target_eval (held-out site, 80 % of its patients):
  auc                 malignant-vs-rest ROC AUC                                   [PRIMARY]
  sens/spec/ppv/f1/bacc at two operating points chosen for >= 90 % malignant sensitivity:
      _src  threshold chosen on source_val (no target labels)                     [strategy 5]
      _site threshold chosen on target_calib (20 % of the site's patients)        [strategy 5]
  ece_raw / ece_cal   15-bin ECE of s before / after temperature scaling
  abst_sens / abst_spec  at the _site threshold, after referring the 20 % of cases whose
      logit(s) is closest to logit(threshold)                                     [strategy 5]
  acc3 / macro_f1_3   3-class argmax accuracy and macro-F1 over the classes present
Aggregation: site value = mean over 3 seeds; arm value = mean over the 4 sites (equal weight).
CIs: two-level bootstrap (2000 replicates, seed 20261204): resample seeds, then patients within each
site's target_eval; comparisons apply the same resample to both arms (paired by site, seed, patient).
"""
import argparse
import csv
import glob
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SITES = ['BUSI', 'BUS_UCLM', 'BUS_BRA', 'BrEaST']
ARMS = ['V3_nofcm', 'V3_seg', 'V3_fcm', 'V3_mgfcm', 'V2ref']   # V2ref: BUSI-only v2 models (strategy-1 reference)
COMPARISONS = [('V3_mgfcm', 'V3_nofcm', 'PRIMARY: mask-guided FCM vs no FCM'),
               ('V3_mgfcm', 'V3_seg', 'secondary: FCM route vs plain mask head'),
               ('V3_mgfcm', 'V3_fcm', 'secondary: effect of mask guidance within FCM'),
               ('V3_seg', 'V3_nofcm', 'secondary: mask supervision without FCM'),
               ('V3_fcm', 'V3_nofcm', 'secondary: FCM (+diversity) without masks')]
METRICS = ['auc', 'sens_src', 'spec_src', 'ppv_src', 'f1_src', 'bacc_src', 'sens_site', 'spec_site', 'ppv_site',
           'f1_site', 'bacc_site', 'ece_raw', 'ece_cal', 'abst_sens', 'abst_spec', 'acc3', 'macro_f1_3']
TARGET_SENS = 0.90
B, BSEED = 2000, 20261204


def read(p):
    rows = list(csv.DictReader(open(p)))
    L = np.array([[float(r[f'logit_{c}']) for c in range(3)] for r in rows])
    y = np.array([int(r['label']) for r in rows])
    pat = np.array([r['patient'] for r in rows])
    return L, y, pat


def softmax(L, T=1.0):
    z = L / T
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def fit_T(L, y):
    grid = np.exp(np.linspace(np.log(0.25), np.log(8), 200))
    nll = [-np.log(softmax(L, t)[np.arange(len(y)), y] + 1e-12).mean() for t in grid]
    return float(grid[int(np.argmin(nll))])


def auc(s, pos):
    pos = pos.astype(bool)
    n1, n0 = pos.sum(), (~pos).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    order = np.argsort(s, kind='mergesort')
    r = np.empty(len(s)); r[order] = np.arange(1, len(s) + 1)
    # average ranks for ties
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=r); r = (sums / cnt)[inv]
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def thr_for_sens(s, pos, target=TARGET_SENS):
    """Largest threshold t with sensitivity(s >= t) >= target."""
    sp = np.sort(s[pos.astype(bool)])[::-1]
    if len(sp) == 0:
        return 0.5
    k = int(np.ceil(target * len(sp))) - 1
    return float(sp[max(k, 0)])


def binm(pred, pos):
    pos = pos.astype(bool); pred = pred.astype(bool)
    tp, fp = (pred & pos).sum(), (pred & ~pos).sum()
    fn, tn = (~pred & pos).sum(), (~pred & ~pos).sum()
    sens = tp / max(tp + fn, 1); spec = tn / max(tn + fp, 1); ppv = tp / max(tp + fp, 1)
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    return sens, spec, ppv, f1, (sens + spec) / 2


def ece(p, pos, bins=15):
    e, edges = 0.0, np.linspace(0, 1, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p > lo) & (p <= hi) if lo > 0 else (p >= lo) & (p <= hi)
        if m.any():
            e += m.mean() * abs(p[m].mean() - pos[m].mean())
    return float(e)


def macro_f1(y, pred):
    f = []
    for c in np.unique(y):
        tp = ((pred == c) & (y == c)).sum(); fp = ((pred == c) & (y != c)).sum(); fn = ((pred != c) & (y == c)).sum()
        f.append(2 * tp / max(2 * tp + fp + fn, 1))
    return float(np.mean(f))


def run_metrics(ev, idx, ctx):
    """Metrics on target_eval rows `idx` (bootstrap resample); ctx holds the fixed thresholds/T."""
    L, y = ev[0][idx], ev[1][idx]
    pos = (y == 1)
    P_raw, P = softmax(L), softmax(L, ctx['T'])
    s = P[:, 1]
    out = {'auc': auc(s, pos)}
    for tag, t in (('src', ctx['t_src']), ('site', ctx['t_site'])):
        out.update(dict(zip([f'{k}_{tag}' for k in ('sens', 'spec', 'ppv', 'f1', 'bacc')], binm(s >= t, pos))))
    out['ece_raw'], out['ece_cal'] = ece(P_raw[:, 1], pos), ece(s, pos)
    lg = lambda v: np.log(np.clip(v, 1e-7, 1 - 1e-7) / (1 - np.clip(v, 1e-7, 1 - 1e-7)))
    dist = np.abs(lg(s) - lg(ctx['t_site']))
    keep = dist >= np.quantile(dist, 0.20)
    out['abst_sens'], out['abst_spec'] = binm((s >= ctx['t_site'])[keep], pos[keep])[:2]
    pred3 = L.argmax(1)
    out['acc3'], out['macro_f1_3'] = float((pred3 == y).mean()), macro_f1(y, pred3)
    return out


def load_runs(runs_dir):
    runs = defaultdict(dict)       # (arm, site) -> seed -> data
    for d in sorted(glob.glob(os.path.join(runs_dir, '*_seed*'))):
        if not os.path.exists(os.path.join(d, 'DONE')):
            continue
        name = os.path.basename(d)
        arm = next(a for a in ARMS if name.startswith(a + '_'))
        site, seed = name[len(arm) + 1:].rsplit('_seed', 1)
        pr = os.path.join(d, 'predictions')
        sv, tc, ev = (read(os.path.join(pr, f'{k}.csv')) for k in ('source_val', 'target_calib', 'target_eval'))
        T = fit_T(*sv[:2])
        ctx = {'T': T, 't_src': thr_for_sens(softmax(sv[0], T)[:, 1], sv[1] == 1),
               't_site': thr_for_sens(softmax(tc[0], T)[:, 1], tc[1] == 1)}
        fin = json.load(open(os.path.join(d, 'final.json')))
        runs[(arm, site)][int(seed)] = {'ev': ev, 'ctx': ctx, 'mech': fin.get('mechanism_target_eval')}
    return runs


def summarise(vals):
    v = np.array(vals, dtype=float)
    return float(np.nanmean(v)), float(np.nanstd(v, ddof=1)) if np.isfinite(v).sum() > 1 else float('nan')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs_dir', default='runs_v3')
    ap.add_argument('--out', default='results/protocol_v3')
    ap.add_argument('--n_boot', type=int, default=B)
    a = ap.parse_args()
    os.chdir(ROOT)
    runs = load_runs(a.runs_dir)
    arms = [x for x in ARMS if any(k[0] == x for k in runs)]
    sites = [s for s in SITES if any(k[1] == s for k in runs)]

    # point estimates
    point = {}            # arm -> site -> seed -> metrics
    for (arm, site), seeds in runs.items():
        for seed, r in seeds.items():
            point.setdefault(arm, {}).setdefault(site, {})[seed] = run_metrics(r['ev'], np.arange(len(r['ev'][1])), r['ctx'])

    # bootstrap indices: per replicate, resampled seeds (shared across sites) + patients per site
    rng = np.random.default_rng(BSEED)
    all_seeds = sorted({s for v in runs.values() for s in v})
    site_pat = {}
    for site in sites:
        ref = next(r for (arm, s), sd in runs.items() if s == site for r in sd.values())
        pats = ref['ev'][2]
        uniq = np.unique(pats)
        site_pat[site] = (uniq, {u: np.where(pats == u)[0] for u in uniq})
    reps = []
    for _ in range(a.n_boot):
        sd = rng.choice(all_seeds, len(all_seeds), replace=True)
        idx = {}
        for site in sites:
            uniq, where = site_pat[site]
            pick = rng.choice(uniq, len(uniq), replace=True)
            idx[site] = np.concatenate([where[u] for u in pick])
        reps.append((sd, idx))

    def arm_value(arm, metric, sd=None, idx=None):
        """Mean over sites of the mean over seeds."""
        per_site = []
        for site in sites:
            seeds = runs.get((arm, site), {})
            use = [s for s in (sd if sd is not None else sorted(seeds)) if s in seeds]
            if not use:
                return np.nan
            if idx is None:
                vals = [point[arm][site][s][metric] for s in use]
            else:
                vals = [run_metrics(seeds[s]['ev'], idx[site], seeds[s]['ctx'])[metric] for s in use]
            per_site.append(np.nanmean(vals))
        return float(np.mean(per_site))

    boot = {arm: [] for arm in arms}            # list of dicts metric->value per replicate
    for sd, idx in reps:
        for arm in arms:
            vals = {}
            for site in sites:
                seeds = runs.get((arm, site), {})
                use = [s for s in sd if s in seeds]
                vals[site] = [run_metrics(seeds[s]['ev'], idx[site], seeds[s]['ctx']) for s in use]
            boot[arm].append({m: float(np.mean([np.nanmean([v[m] for v in vals[site]]) for site in sites]))
                              for m in METRICS})

    res = {'sites': sites, 'arms': {}, 'per_site': {}, 'comparisons': [], 'mechanism': {}, 'per_run': {},
           'n_boot': a.n_boot, 'target_sensitivity': TARGET_SENS}
    for arm in arms:
        res['arms'][arm] = {m: {'mean': arm_value(arm, m),
                                'ci95': [float(np.nanpercentile([b[m] for b in boot[arm]], 2.5)),
                                         float(np.nanpercentile([b[m] for b in boot[arm]], 97.5))]} for m in METRICS}
        res['per_site'][arm] = {site: {m: dict(zip(('mean', 'sd'), summarise([v[m] for v in point[arm][site].values()])))
                                       for m in METRICS} for site in sites if site in point[arm]}
        res['per_run'][arm] = {f'{site}_seed{s}': {**point[arm][site][s], **{k: v for k, v in runs[(arm, site)][s]['ctx'].items()}}
                               for site in sites if site in point[arm] for s in point[arm][site]}
        mech = [r['mech'] for (ar, _), sd in runs.items() if ar == arm for r in sd.values() if r['mech']]
        if mech:
            keys = [k for k in mech[0] if isinstance(mech[0][k], (int, float)) and mech[0][k] is not None]
            res['mechanism'][arm] = {k: {'mean': float(np.mean([m[k] for m in mech if m.get(k) is not None])),
                                         'min': float(np.min([m[k] for m in mech if m.get(k) is not None])),
                                         'max': float(np.max([m[k] for m in mech if m.get(k) is not None]))} for k in keys}
            res['mechanism'][arm]['n_runs'] = len(mech)
            res['mechanism'][arm]['runs_passing_both'] = int(sum(
                m['gate_within_image_spatial_std'] >= 0.02 and m['pred_changed_by_constant_membership'] >= 0.01 for m in mech))
    for x, y_, role in COMPARISONS:
        if x not in arms or y_ not in arms:
            continue
        d = {}
        for m in METRICS:
            diffs = np.array([bx[m] - by[m] for bx, by in zip(boot[x], boot[y_])])
            pairs = [(point[x][s][k][m], point[y_][s][k][m]) for s in sites for k in point[x].get(s, {}) if k in point[y_].get(s, {})]
            d[m] = {'mean': arm_value(x, m) - arm_value(y_, m),
                    'ci95': [float(np.nanpercentile(diffs, 2.5)), float(np.nanpercentile(diffs, 97.5))],
                    'pairs_favouring_a': int(sum(p > q for p, q in pairs)), 'n_pairs': len(pairs),
                    'per_site': {s: float(np.mean([point[x][s][k][m] - point[y_][s][k][m] for k in point[x][s] if k in point[y_][s]]))
                                 for s in sites if s in point[x] and s in point[y_]}}
        res['comparisons'].append({'a': x, 'b': y_, 'role': role, 'diff': d})

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out / 'results.json', 'w'), indent=1, default=float)

    show = [('auc', 'Malig. AUC'), ('sens_site', 'Sens @site thr'), ('spec_site', 'Spec @site thr'),
            ('ppv_site', 'PPV @site thr'), ('f1_site', 'F1 @site thr'), ('sens_src', 'Sens @source thr'),
            ('spec_src', 'Spec @source thr'), ('ece_cal', 'ECE (cal.)'), ('macro_f1_3', '3-class macro-F1'), ('acc3', '3-class acc.')]
    pc = lambda v: f'{100 * v:.1f}'
    md = ['# Protocol v3: leave-one-site-out results', '',
          f"Held-out sites: {', '.join(sites)}. Each value = mean over sites of the mean over seeds, on the held-out "
          "site's target_eval patients (80 %). [two-level bootstrap 95 % CI]. Thresholds target "
          f"{int(100 * TARGET_SENS)} % malignant sensitivity.", '',
          '| arm | ' + ' | '.join(h for _, h in show) + ' |', '|---|' + '---|' * len(show)]
    for arm in arms:
        md.append(f'| {arm} | ' + ' | '.join(f"{pc(res['arms'][arm][k]['mean'])} [{pc(res['arms'][arm][k]['ci95'][0])}, "
                                              f"{pc(res['arms'][arm][k]['ci95'][1])}]" for k, _ in show) + ' |')
    md += ['', '| a − b | role | ' + ' | '.join('Δ ' + h for _, h in show[:5]) + ' |', '|---|---|' + '---|' * 5]
    for c in res['comparisons']:
        cells = []
        for k, _ in show[:5]:
            v = c['diff'][k]
            star = ' *' if v['ci95'][0] > 0 or v['ci95'][1] < 0 else ''
            cells.append(f"{100 * v['mean']:+.1f} [{100 * v['ci95'][0]:+.1f}, {100 * v['ci95'][1]:+.1f}]{star}")
        md.append(f"| {c['a']} − {c['b']} | {c['role']} | " + ' | '.join(cells) + ' |')
    md += ['', '`*` = 95 % CI excludes 0.', '', '## Per held-out site (mean ± SD over seeds)', '',
           '| arm | site | ' + ' | '.join(h for _, h in show) + ' |', '|---|---|' + '---|' * len(show)]
    for arm in arms:
        for site in sites:
            if site in res['per_site'][arm]:
                ps = res['per_site'][arm][site]
                md.append(f'| {arm} | {site} | ' + ' | '.join(f"{pc(ps[k]['mean'])} ± {pc(ps[k]['sd'])}" for k, _ in show) + ' |')
    if res['mechanism']:
        md += ['', '## Mechanism (target_eval; thresholds: gate SD ≥ 0.02 and ≥ 1 % predictions changed)', '',
               '| arm | runs passing both | gate SD within image | % preds changed (U → mean) | U0 lesion pixel AUC | U0 soft Dice | max |center cos| |',
               '|---|---|---|---|---|---|---|']
        for arm, m in res['mechanism'].items():
            f = lambda k, s=1: f"{s * m[k]['mean']:.3g} ({s * m[k]['min']:.3g}–{s * m[k]['max']:.3g})" if k in m else 'n/a'
            md.append(f"| {arm} | {m['runs_passing_both']}/{m['n_runs']} | {f('gate_within_image_spatial_std')} | "
                      f"{f('pred_changed_by_constant_membership', 100)} | {f('U0_lesion_pixel_auc')} | "
                      f"{f('U0_soft_dice_lesion_images')} | {f('center_cosine_offdiag_max_abs')} |")
    (out / 'SUMMARY.md').write_text('\n'.join(md) + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
