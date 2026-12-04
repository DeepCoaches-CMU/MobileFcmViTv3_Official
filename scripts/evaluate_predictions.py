"""
P1.2 — single-source evaluation CLI. Every number reported by the project is
computed here from per-sample prediction CSVs (schema: mobilefcmvitv3/scripts/predict.py).
Deterministic: fixed bootstrap seed, no model code involved.

Definitions (Protocol v1 §5):
  confusion matrix rows = true class, cols = predicted class; checks sum == N
  accuracy, balanced accuracy (= macro recall), macro precision / recall / F1
  per class: precision, recall (sensitivity), specificity, F1, one-vs-rest ROC AUC
  malignant sensitivity = recall of class 'malignant' (clinical primary)
  macro ROC AUC = mean of one-vs-rest AUCs; log loss = mean CE of stored probs
  CIs: 95 % percentile bootstrap that resamples PATIENT GROUPS (patient_id),
       not images, so near-duplicate clusters move together (2000 reps).

Subcommands:
  metrics  PRED.csv [--json OUT] [--cm_png OUT]
  compare  A.csv B.csv               paired difference (A - B) on identical images:
                                     group-bootstrap CI + exact McNemar test
  arms     --a a_s1.csv a_s2.csv ... --b b_s1.csv ...  [--json OUT]
           multi-seed arm comparison. Files are paired by position (same seed).
           Reports per-seed metrics, mean +- sd over seeds, mean paired
           difference with a two-level bootstrap (resample patient groups,
           then seeds) — seeds are not patients (P2.6).
"""
import argparse
import csv
import json
import math
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

N_BOOT = 2000
SEED = 20261202
HEADLINE = ['accuracy', 'balanced_accuracy', 'macro_f1', 'malignant_sensitivity', 'macro_roc_auc']


def load(path):
    rows = list(csv.DictReader(open(path)))
    classes = [k[5:] for k in rows[0] if k.startswith('prob_')]
    rows.sort(key=lambda r: r['image_id'])
    ids = [r['image_id'] for r in rows]
    assert len(set(ids)) == len(ids), f'{path}: duplicate image_id'
    y = np.array([int(r['true_label']) for r in rows])
    yp = np.array([int(r['pred_label']) for r in rows])
    P = np.array([[float(r[f'prob_{c}']) for c in classes] for r in rows])
    assert np.allclose(P.sum(1), 1, atol=1e-4), f'{path}: probabilities do not sum to 1'
    assert (P.argmax(1) == yp).all(), f'{path}: pred_label != argmax(probs)'
    g = [r.get('patient_id') or r['image_id'] for r in rows]
    return {'path': path, 'classes': classes, 'ids': ids, 'y': y, 'yp': yp, 'P': P, 'groups': g,
            'n_missing_pid': sum(1 for r in rows if not r.get('patient_id'))}


def point(y, yp, P, K):
    cm = np.zeros((K, K), int)
    np.add.at(cm, (y, yp), 1)
    assert cm.sum() == len(y)
    tp = np.diag(cm).astype(float)
    sup, predn = cm.sum(1), cm.sum(0)
    prec = np.divide(tp, predn, out=np.zeros(K), where=predn > 0)
    rec = np.divide(tp, sup, out=np.zeros(K), where=sup > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(K), where=(prec + rec) > 0)
    spec = np.array([(cm.sum() - sup[k] - predn[k] + cm[k, k]) / (cm.sum() - sup[k]) for k in range(K)])
    auc = []
    for k in range(K):
        yb = (y == k).astype(int)
        auc.append(roc_auc_score(yb, P[:, k]) if 0 < yb.sum() < len(yb) else float('nan'))
    return cm, prec, rec, spec, f1, np.array(auc)


def summarize(d, idx=None):
    K = len(d['classes'])
    y, yp, P = (d['y'], d['yp'], d['P']) if idx is None else (d['y'][idx], d['yp'][idx], d['P'][idx])
    cm, prec, rec, spec, f1, auc = point(y, yp, P, K)
    mi = d['classes'].index('malignant') if 'malignant' in d['classes'] else None
    return {
        'accuracy': float(np.trace(cm) / cm.sum()),
        'balanced_accuracy': float(rec.mean()),
        'macro_precision': float(prec.mean()), 'macro_recall': float(rec.mean()), 'macro_f1': float(f1.mean()),
        'malignant_sensitivity': float(rec[mi]) if mi is not None else float('nan'),
        'malignant_specificity': float(spec[mi]) if mi is not None else float('nan'),
        'macro_roc_auc': float(np.nanmean(auc)),
        'log_loss': float(-np.log(np.clip(P[np.arange(len(y)), y], 1e-12, None)).mean()),
        '_cm': cm, '_per_class': {c: {'precision': float(prec[k]), 'recall_sensitivity': float(rec[k]),
                                      'specificity': float(spec[k]), 'f1': float(f1[k]), 'roc_auc': float(auc[k]),
                                      'support': int(cm[k].sum())} for k, c in enumerate(d['classes'])},
    }


def group_index(groups):
    uniq = sorted(set(groups))
    pos = {g: i for i, g in enumerate(uniq)}
    members = [[] for _ in uniq]
    for i, g in enumerate(groups):
        members[pos[g]].append(i)
    return [np.array(m) for m in members]


def boot_groups(members, rng):
    pick = rng.integers(0, len(members), len(members))
    return np.concatenate([members[i] for i in pick])


def ci(vals):
    v = np.array([x for x in vals if not math.isnan(x)])
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else [float('nan')] * 2


def cmd_metrics(a):
    d = load(a.csv)
    s = summarize(d)
    members = group_index(d['groups'])
    rng = np.random.default_rng(SEED)
    bs = {k: [] for k in HEADLINE}
    for _ in range(N_BOOT):
        b = summarize(d, boot_groups(members, rng))
        for k in HEADLINE:
            bs[k].append(b[k])
    out = {'file': a.csv, 'n_images': len(d['y']), 'n_patient_groups': len(members),
           'images_without_patient_id': d['n_missing_pid'], 'classes': d['classes'],
           'class_support': {c: int(x) for c, x in zip(d['classes'], s['_cm'].sum(1))},
           'confusion_matrix_rows_true_cols_pred': s['_cm'].tolist(),
           **{k: v for k, v in s.items() if not k.startswith('_')},
           'per_class': s['_per_class'],
           'ci95_group_bootstrap': {k: ci(bs[k]) for k in HEADLINE},
           'bootstrap': {'reps': N_BOOT, 'seed': SEED, 'unit': 'patient_id group'}}
    if a.cm_png:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(4, 4))
        cm = s['_cm']
        ax.imshow(cm, cmap='Blues')
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, str(cm[i, j]), ha='center', va='center',
                        color='white' if cm[i, j] > cm.max() / 2 else 'black')
        ax.set_xticks(range(len(d['classes'])), d['classes'])
        ax.set_yticks(range(len(d['classes'])), d['classes'])
        ax.set_xlabel('Predicted'), ax.set_ylabel('True')
        ax.set_title(f'n={len(d["y"])} (generated from {a.csv.split("/")[-1]})', fontsize=7)
        fig.tight_layout()
        fig.savefig(a.cm_png, dpi=200)
    emit(out, a.json)


def check_paired(A, B):
    assert A['ids'] == B['ids'], f"{A['path']} and {B['path']} cover different images"
    assert (A['y'] == B['y']).all(), 'true labels disagree'


def mcnemar_exact(ca, cb):
    b = int(((ca == 1) & (cb == 0)).sum())
    c = int(((ca == 0) & (cb == 1)).sum())
    n = b + c
    if n == 0:
        return b, c, 1.0
    k = min(b, c)
    p = 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return b, c, min(1.0, p)


def cmd_compare(a):
    A, B = load(a.a), load(a.b)
    check_paired(A, B)
    sa, sb = summarize(A), summarize(B)
    members = group_index(A['groups'])
    rng = np.random.default_rng(SEED)
    diffs = {k: [] for k in HEADLINE}
    for _ in range(N_BOOT):
        idx = boot_groups(members, rng)
        x, z = summarize(A, idx), summarize(B, idx)
        for k in HEADLINE:
            diffs[k].append(x[k] - z[k])
    b, c, p = mcnemar_exact((A['yp'] == A['y']).astype(int), (B['yp'] == B['y']).astype(int))
    emit({'a': a.a, 'b': a.b, 'n_images': len(A['y']), 'n_patient_groups': len(members),
          'difference_a_minus_b': {k: sa[k] - sb[k] for k in HEADLINE},
          'ci95_group_bootstrap': {k: ci(diffs[k]) for k in HEADLINE},
          'mcnemar_exact': {'a_right_b_wrong': b, 'a_wrong_b_right': c, 'p': p}}, a.json)


def cmd_arms(a):
    assert len(a.a) == len(a.b), 'arms must have the same number of seeds (paired by position)'
    A = [load(p) for p in a.a]
    B = [load(p) for p in a.b]
    for x in A + B:
        check_paired(A[0], x)
    per_a = [summarize(x) for x in A]
    per_b = [summarize(x) for x in B]
    members = group_index(A[0]['groups'])
    rng = np.random.default_rng(SEED)
    S = len(A)
    diffs = {k: [] for k in HEADLINE}
    ma = {k: [] for k in HEADLINE}
    mb = {k: [] for k in HEADLINE}
    for _ in range(N_BOOT):
        idx = boot_groups(members, rng)
        seeds = rng.integers(0, S, S)
        va = [summarize(A[s], idx) for s in seeds]
        vb = [summarize(B[s], idx) for s in seeds]
        for k in HEADLINE:
            xa = np.mean([v[k] for v in va])
            xb = np.mean([v[k] for v in vb])
            ma[k].append(xa)
            mb[k].append(xb)
            diffs[k].append(xa - xb)

    def agg(per):
        return {k: {'mean': float(np.mean([p[k] for p in per])), 'sd': float(np.std([p[k] for p in per], ddof=1)) if S > 1 else 0.0,
                    'per_seed': [p[k] for p in per]} for k in HEADLINE}
    emit({'arm_a': a.a, 'arm_b': a.b, 'n_seeds': S, 'n_images': len(A[0]['y']),
          'n_patient_groups': len(members),
          'arm_a_summary': agg(per_a), 'arm_b_summary': agg(per_b),
          'arm_a_ci95_two_level': {k: ci(ma[k]) for k in HEADLINE},
          'arm_b_ci95_two_level': {k: ci(mb[k]) for k in HEADLINE},
          'paired_difference_a_minus_b': {k: {
              'mean': float(np.mean([pa[k] - pb[k] for pa, pb in zip(per_a, per_b)])),
              'per_seed': [pa[k] - pb[k] for pa, pb in zip(per_a, per_b)],
              'ci95_two_level_bootstrap': ci(diffs[k])} for k in HEADLINE},
          'bootstrap': {'reps': N_BOOT, 'seed': SEED, 'levels': ['patient_id group', 'seed']}}, a.json)


def emit(obj, path):
    s = json.dumps(obj, indent=2, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
    if path:
        open(path, 'w').write(s + '\n')
    print(s)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest='cmd', required=True)
    m = sp.add_parser('metrics')
    m.add_argument('csv')
    m.add_argument('--json')
    m.add_argument('--cm_png')
    c = sp.add_parser('compare')
    c.add_argument('a')
    c.add_argument('b')
    c.add_argument('--json')
    r = sp.add_parser('arms')
    r.add_argument('--a', nargs='+', required=True)
    r.add_argument('--b', nargs='+', required=True)
    r.add_argument('--json')
    a = ap.parse_args()
    {'metrics': cmd_metrics, 'compare': cmd_compare, 'arms': cmd_arms}[a.cmd](a)


if __name__ == '__main__':
    sys.exit(main())
