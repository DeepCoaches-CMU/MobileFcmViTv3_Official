"""Protocol v4 analysis (pre-registered in protocol/v4/Protocol_v4.md §5).

Units are (arm, inference mode): mode 'full' = whole image; 'ctx' = context suppressed with the model's own
lesion map. Metric definitions (AUC, thresholds for >= 90 % sensitivity on source_val / target_calib, ECE,
abstention, 3-class) are imported unchanged from scripts/protocol_v3_results.py.

Settings:
  fresh  fold ALL; sites = BUDIAT, TUHD (never used for any decision); per-site target_eval / target_calib.
  loso   folds BUSI, BUS_UCLM, BUS_BRA, BrEaST (sites re-used from v3/S2: secondary replication only).
Value = mean over sites of the mean over seeds. CI: two-level bootstrap (2000; seed 20261206): seeds, then
patients within each site; comparisons use the same resample for both units.
Co-primary (fresh, malignant AUC, 97.5 % CIs = Bonferroni for 2):
  P1 context suppression: S_ctx|ctx - S_base|full
  P2 distillation:        S_kd|full - S_base|full
"""
import argparse
import csv
import glob
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'scripts'))
from protocol_v3_results import fit_T, softmax, thr_for_sens, run_metrics, METRICS  # noqa: E402

ARMS = ['T_convnext', 'S_base', 'S_ctx', 'S_kd', 'S_kd_ctx']
FRESH = ['BUDIAT', 'TUHD']
LOSO = ['BUSI', 'BUS_UCLM', 'BUS_BRA', 'BrEaST']
PRIMARY = [('S_ctx|ctx', 'S_base|full', 'P1 PRIMARY: context suppression'),
           ('S_kd|full', 'S_base|full', 'P2 PRIMARY: distillation')]
SECONDARY = [('S_kd_ctx|ctx', 'S_base|full', 'both vs base'),
             ('S_base|ctx', 'S_base|full', 'inference-only context suppression'),
             ('S_kd_ctx|ctx', 'S_kd|full', 'ctx given KD'),
             ('S_kd_ctx|ctx', 'S_ctx|ctx', 'KD given ctx'),
             ('S_ctx|full', 'S_base|full', 'ctx-trained model, full-image inference'),
             ('T_convnext|full', 'S_base|full', 'teacher vs student'),
             ('S_kd|full', 'T_convnext|full', 'distilled student vs teacher')]
B, BSEED = 2000, 20261206


def read(p):
    rows = list(csv.DictReader(open(p)))
    return (np.array([[float(r[f'logit_{c}']) for c in range(3)] for r in rows]),
            np.array([int(r['label']) for r in rows]), np.array([r['patient'] for r in rows]),
            np.array([r['site'] for r in rows]))


def load(runs_dir):
    units = defaultdict(dict)            # (unit, setting, site) -> seed -> {'ev', 'ctx'}
    for d in sorted(glob.glob(os.path.join(runs_dir, '*_seed*'))):
        if not os.path.exists(os.path.join(d, 'DONE')):
            continue
        name = os.path.basename(d)
        arm = next(a for a in sorted(ARMS, key=len, reverse=True) if name.startswith(a + '_'))
        fold, seed = name[len(arm) + 1:].rsplit('_seed', 1)
        for mode in ('full', 'ctx'):
            pr = os.path.join(d, 'predictions', f'source_val_{mode}.csv')
            if not os.path.exists(pr):
                continue
            sv = read(pr)
            tc = read(os.path.join(d, 'predictions', f'target_calib_{mode}.csv'))
            te = read(os.path.join(d, 'predictions', f'target_eval_{mode}.csv'))
            T = fit_T(sv[0], sv[1])
            t_src = thr_for_sens(softmax(sv[0], T)[:, 1], sv[1] == 1)
            sites = FRESH if fold == 'ALL' else [fold]
            for s in sites:
                ci, ei = tc[3] == s, te[3] == s
                ctx = {'T': T, 't_src': t_src, 't_site': thr_for_sens(softmax(tc[0][ci], T)[:, 1], tc[1][ci] == 1)}
                units[(f'{arm}|{mode}', 'fresh' if fold == 'ALL' else 'loso', s)][int(seed)] = {
                    'ev': (te[0][ei], te[1][ei], te[2][ei]), 'ctx': ctx}
    return units


def no_lesion_frac(runs_dir):
    """Fraction of target_eval images where the own lesion map found no pixel > 0.5 (ctx mode), per arm/setting/site."""
    acc = defaultdict(list)
    for d in sorted(glob.glob(os.path.join(runs_dir, '*_seed*', 'predictions', 'target_eval_ctx.csv'))):
        name = Path(d).parent.parent.name
        arm = next(a for a in sorted(ARMS, key=len, reverse=True) if name.startswith(a + '_'))
        fold = name[len(arm) + 1:].rsplit('_seed', 1)[0]
        for r in csv.DictReader(open(d)):
            acc[f"{arm}|{'fresh' if fold == 'ALL' else 'loso'}|{r['site']}"].append(r['lesion_found'] in ('0', 'False', '0.0'))
    return {k: float(np.mean(v)) for k, v in sorted(acc.items())}


def analyse(units, setting, sites, n_boot):
    names = sorted({u for (u, st, _) in units if st == setting})
    seeds = sorted({sd for (u, st, s), v in units.items() if st == setting for sd in v})
    point = {u: {s: {sd: run_metrics(r['ev'], np.arange(len(r['ev'][1])), r['ctx'])
                     for sd, r in units[(u, setting, s)].items()} for s in sites if (u, setting, s) in units} for u in names}
    ref = {s: next(r['ev'][2] for (u, st, ss), v in units.items() if st == setting and ss == s for r in v.values()) for s in sites}
    rng = np.random.default_rng(BSEED)
    reps = []
    for _ in range(n_boot):
        sd = rng.choice(seeds, len(seeds), replace=True)
        idx = {}
        for s in sites:
            uniq = np.unique(ref[s])
            where = {p: np.where(ref[s] == p)[0] for p in uniq}
            idx[s] = np.concatenate([where[p] for p in rng.choice(uniq, len(uniq), replace=True)])
        reps.append((sd, idx))
    boot = {u: [] for u in names}
    for sd, idx in reps:
        for u in names:
            per = []
            for s in sites:
                runs = units.get((u, setting, s), {})
                vals = [run_metrics(runs[k]['ev'], idx[s], runs[k]['ctx']) for k in sd if k in runs]
                per.append({m: np.nanmean([v[m] for v in vals]) for m in METRICS})
            boot[u].append({m: float(np.mean([p[m] for p in per])) for m in METRICS})
    val = lambda u, m: float(np.mean([np.mean([v[m] for v in point[u][s].values()]) for s in sites]))
    out = {'sites': sites, 'units': {}, 'per_site': {}, 'comparisons': []}
    for u in names:
        out['units'][u] = {m: {'mean': val(u, m), 'ci95': [float(np.nanpercentile([b[m] for b in boot[u]], q)) for q in (2.5, 97.5)]}
                           for m in METRICS}
        out['per_site'][u] = {s: {m: {'mean': float(np.mean([v[m] for v in point[u][s].values()])),
                                      'sd': float(np.std([v[m] for v in point[u][s].values()], ddof=1))} for m in METRICS}
                              for s in sites}
    for a, b, role in PRIMARY + SECONDARY:
        if a not in names or b not in names:
            continue
        lo, hi = (1.25, 98.75) if role.startswith('P') and 'PRIMARY' in role and setting == 'fresh' else (2.5, 97.5)
        d = {}
        for m in METRICS:
            diffs = [x[m] - y[m] for x, y in zip(boot[a], boot[b])]
            d[m] = {'mean': val(a, m) - val(b, m), 'ci': [float(np.nanpercentile(diffs, lo)), float(np.nanpercentile(diffs, hi))],
                    'ci_level': hi - lo,
                    'per_site': {s: float(np.mean([point[a][s][k][m] - point[b][s][k][m] for k in point[a][s] if k in point[b][s]]))
                                 for s in sites}}
        out['comparisons'].append({'a': a, 'b': b, 'role': role, 'diff': d})
    return out


def md_table(res, title):
    pc = lambda v: f'{100 * v:.1f}'
    show = [('auc', 'Malig. AUC'), ('sens_site', 'Sens @site'), ('spec_site', 'Spec @site'), ('ppv_site', 'PPV @site'),
            ('f1_site', 'F1 @site'), ('sens_src', 'Sens @source'), ('spec_src', 'Spec @source'), ('acc3', 'Acc (argmax)')]
    L = [f'## {title} (sites: {", ".join(res["sites"])})', '',
         '| unit | ' + ' | '.join(h for _, h in show) + ' |', '|---|' + '---|' * len(show)]
    for u, v in res['units'].items():
        L.append(f'| {u} | ' + ' | '.join(f"{pc(v[k]['mean'])} [{pc(v[k]['ci95'][0])}, {pc(v[k]['ci95'][1])}]" for k, _ in show) + ' |')
    L += ['', '| a − b | role | CI level | ' + ' | '.join('Δ ' + h for _, h in show[:5]) + ' |', '|---|---|---|' + '---|' * 5]
    for c in res['comparisons']:
        cells = []
        for k, _ in show[:5]:
            v = c['diff'][k]
            star = ' *' if v['ci'][0] > 0 or v['ci'][1] < 0 else ''
            cells.append(f"{100 * v['mean']:+.1f} [{100 * v['ci'][0]:+.1f}, {100 * v['ci'][1]:+.1f}]{star}")
        L.append(f"| {c['a']} − {c['b']} | {c['role']} | {c['diff']['auc']['ci_level']:.1f} % | " + ' | '.join(cells) + ' |')
    L += ['', '### Per site, malignant AUC (mean ± SD over seeds)', '', '| unit | ' + ' | '.join(res['sites']) + ' |',
          '|---|' + '---|' * len(res['sites'])]
    for u, v in res['per_site'].items():
        L.append(f'| {u} | ' + ' | '.join(f"{pc(v[s]['auc']['mean'])} ± {pc(v[s]['auc']['sd'])}" for s in res['sites']) + ' |')
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs_dir', default='runs_v4')
    ap.add_argument('--out', default='results/protocol_v4')
    ap.add_argument('--n_boot', type=int, default=B)
    a = ap.parse_args()
    os.chdir(ROOT)
    units = load(a.runs_dir)
    res = {}
    if any(st == 'fresh' for (_, st, _) in units):
        res['fresh'] = analyse(units, 'fresh', FRESH, a.n_boot)
    loso_sites = [s for s in LOSO if any(st == 'loso' and ss == s for (_, st, ss) in units)]
    if loso_sites:
        res['loso'] = analyse(units, 'loso', loso_sites, a.n_boot)
    res['no_lesion_found_frac'] = no_lesion_frac(a.runs_dir)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out / 'results.json', 'w'), indent=1)
    md = ['# Protocol v4: context suppression × distillation', '',
          'Value = mean over sites of the mean over seeds [two-level bootstrap CI]. Thresholds target ≥ 90 % malignant '
          'sensitivity. `*` = CI excludes 0. Co-primary comparisons on the fresh sites use 97.5 % CIs (Bonferroni).', '']
    if 'fresh' in res:
        md += md_table(res['fresh'], 'FRESH external sites (primary)') + ['']
    if 'loso' in res:
        md += md_table(res['loso'], 'Leave-one-site-out (secondary replication; sites re-used)')
    md += ['', '## Fraction of target_eval images with no lesion found by the own map (ctx mode; whole image kept)', '',
           '| arm / setting / site | fraction |', '|---|---|'] + [f'| {k} | {100 * v:.1f} % |' for k, v in res['no_lesion_found_frac'].items()]
    (out / 'SUMMARY.md').write_text('\n'.join(md) + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
