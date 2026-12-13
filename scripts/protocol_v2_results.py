"""
Protocol v2 results (corrected FCM), exactly as pre-registered in protocol/v2/Protocol_v2.md §5.

  python scripts/protocol_v2_results.py            # -> results/protocol_v2/{cv,external}/SUMMARY.md + JSON

CV: per run, metrics on its fold's held-out groups. Arm score = mean over 5 folds x 3 seeds.
Paired difference by (fold, seed). Two-level bootstrap: resample seeds, and resample groups
within each fold (folds are fixed strata). External: per run on BUS-UCLM; bootstrap resamples
patients and models.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from evaluate_predictions import N_BOOT, SEED, boot_groups, ci, group_index, load, summarize  # noqa: E402

ARMS = ['V2_full', 'V2_const', 'V2_nofcm']
FOLDS, SEEDS = [0, 1, 2, 3, 4], [11, 22, 33]
KEYS = ['macro_f1', 'malignant_sensitivity', 'accuracy', 'balanced_accuracy', 'macro_roc_auc']
COMPS = [('V2_full', 'V2_nofcm', 'PRIMARY: corrected FCM vs no FCM'),
         ('V2_full', 'V2_const', 'secondary: spatial map vs uniform map (same parameters)'),
         ('V2_const', 'V2_nofcm', 'secondary: gating parameters alone')]


def path(arm, f, s, name):
    return ROOT / 'runs_v2' / f'{arm}_fold{f}_seed{s:02d}_splitV3' / 'predictions' / name


def mean_metrics(per):
    return {k: float(np.mean([p[k] for p in per])) for k in KEYS}


def cv_block(D, out):
    """D[arm][(f,s)] = loaded CSV on fold f's held-out images."""
    members = {f: group_index(D[ARMS[0]][(f, SEEDS[0])]['groups']) for f in FOLDS}
    point = {a: {fs: summarize(D[a][fs]) for fs in D[a]} for a in ARMS}
    rng = np.random.default_rng(SEED)
    boot = {a: {k: [] for k in KEYS} for a in ARMS}
    for _ in range(N_BOOT):
        seeds = rng.choice(SEEDS, len(SEEDS))
        idx = {f: boot_groups(members[f], rng) for f in FOLDS}
        for a in ARMS:
            vals = [summarize(D[a][(f, s)], idx[f]) for f in FOLDS for s in seeds]
            for k in KEYS:
                boot[a][k].append(np.nanmean([v[k] for v in vals]))
    res = {'arms': {}, 'comparisons': [], 'per_run': {}}
    for a in ARMS:
        runs = [point[a][(f, s)] for f in FOLDS for s in SEEDS]
        res['arms'][a] = {k: {'mean': float(np.mean([r[k] for r in runs])),
                              'sd_over_runs': float(np.std([r[k] for r in runs], ddof=1)),
                              'ci95': ci(boot[a][k])} for k in KEYS}
        res['per_run'][a] = {f'fold{f}_seed{s}': {k: point[a][(f, s)][k] for k in KEYS} for f in FOLDS for s in SEEDS}
    for x, y, role in COMPS:
        d = {}
        for k in KEYS:
            pairs = [point[x][(f, s)][k] - point[y][(f, s)][k] for f in FOLDS for s in SEEDS]
            diffs = np.array(boot[x][k]) - np.array(boot[y][k])
            d[k] = {'mean': float(np.mean(pairs)), 'ci95': ci(diffs),
                    'pairs_favouring_a': int(sum(p > 0 for p in pairs)), 'n_pairs': len(pairs),
                    'per_fold_mean': [float(np.mean([point[x][(f, s)][k] - point[y][(f, s)][k] for s in SEEDS]))
                                      for f in FOLDS]}
        res['comparisons'].append({'a': x, 'b': y, 'role': role, 'diff': d})
    return res


def ext_block(E):
    """E[arm] = list of 15 loaded CSVs on BUS-UCLM (same images)."""
    members = group_index(E[ARMS[0]][0]['groups'])
    point = {a: [summarize(d) for d in E[a]] for a in ARMS}
    rng = np.random.default_rng(SEED)
    boot = {a: {k: [] for k in KEYS} for a in ARMS}
    n = len(E[ARMS[0]])
    for _ in range(N_BOOT):
        idx = boot_groups(members, rng)
        models = rng.integers(0, n, n)      # paired by (fold, seed) position across arms
        for a in ARMS:
            vals = [summarize(E[a][m], idx) for m in models]
            for k in KEYS:
                boot[a][k].append(np.nanmean([v[k] for v in vals]))
    res = {'n_patients': len(members), 'n_images': len(E[ARMS[0]][0]['y']), 'arms': {}, 'comparisons': []}
    for a in ARMS:
        res['arms'][a] = {k: {'mean': float(np.mean([p[k] for p in point[a]])),
                              'sd_over_models': float(np.std([p[k] for p in point[a]], ddof=1)),
                              'ci95': ci(boot[a][k])} for k in KEYS}
    for x, y, role in COMPS:
        res['comparisons'].append({'a': x, 'b': y, 'role': role, 'diff': {
            k: {'mean': float(np.mean([p[k] - q[k] for p, q in zip(point[x], point[y])])),
                'ci95': ci(np.array(boot[x][k]) - np.array(boot[y][k]))} for k in KEYS}})
    return res


def md(res, title, n_note):
    f = lambda v: f'{100 * v:.1f}'
    L = [f'# Protocol v2: {title}', '', n_note, '', '| arm | ' + ' | '.join(KEYS) + ' |', '|---|' + '---|' * len(KEYS)]
    for a, s in res['arms'].items():
        sd = s[KEYS[0]].get('sd_over_runs', s[KEYS[0]].get('sd_over_models'))
        L.append(f'| {a} | ' + ' | '.join(
            f"{f(s[k]['mean'])} ± {f(s[k].get('sd_over_runs', s[k].get('sd_over_models')))} [{f(s[k]['ci95'][0])}, {f(s[k]['ci95'][1])}]"
            for k in KEYS) + ' |')
    L += ['', '| a − b | role | ' + ' | '.join(f'Δ {k}' for k in KEYS) + ' |', '|---|---|' + '---|' * len(KEYS)]
    for c in res['comparisons']:
        cells = []
        for k in KEYS:
            d = c['diff'][k]
            star = ' *' if d['ci95'][0] > 0 or d['ci95'][1] < 0 else ''
            extra = f" ({d['pairs_favouring_a']}/{d['n_pairs']} pairs)" if 'n_pairs' in d else ''
            cells.append(f"{100 * d['mean']:+.1f} [{100 * d['ci95'][0]:+.1f}, {100 * d['ci95'][1]:+.1f}]{star}{extra}")
        L.append(f"| {c['a']} − {c['b']} | {c['role']} | " + ' | '.join(cells) + ' |')
    L += ['', '`*` = 95 % CI excludes 0. Percentages; mean ± SD over runs [two-level bootstrap 95 % CI].']
    return '\n'.join(L) + '\n'


def main():
    missing = [str(path(a, f, s, n)) for a in ARMS for f in FOLDS for s in SEEDS for n in ('cv.csv', 'external.csv')
               if not path(a, f, s, n).exists()]
    if missing:
        sys.exit(f'{len(missing)} prediction files missing, e.g. {missing[:3]}')
    out = ROOT / 'results/protocol_v2'
    D = {a: {(f, s): load(str(path(a, f, s, 'cv.csv'))) for f in FOLDS for s in SEEDS} for a in ARMS}
    for f in FOLDS:                                  # pairing sanity: same images per fold across arms/seeds
        ref = D[ARMS[0]][(f, SEEDS[0])]
        assert all(D[a][(f, s)]['ids'] == ref['ids'] for a in ARMS for s in SEEDS), f'fold {f} image sets differ'
    cv = cv_block(D, out)
    E = {a: [load(str(path(a, f, s, 'external.csv'))) for f in FOLDS for s in SEEDS] for a in ARMS}
    ext = ext_block(E)
    for name, res, note in (('cv', cv, f'Grouped 5-fold CV over v3 train+val (648 images), 3 seeds per fold; final '
                                         f'weights after 100 epochs; scored on each fold\'s held-out groups.'),
                            ('external', ext, f"BUS-UCLM: {ext['n_images']} images, {ext['n_patients']} patients; "
                                              '15 models per arm (5 folds x 3 seeds).')):
        (out / name).mkdir(parents=True, exist_ok=True)
        json.dump(res, open(out / name / 'results.json', 'w'), indent=1)
        (out / name / 'SUMMARY.md').write_text(md(res, name, note))
        print(md(res, name, note))


if __name__ == '__main__':
    main()
