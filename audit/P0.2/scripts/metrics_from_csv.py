"""
Compute every reported metric from ONE per-sample prediction CSV
(single source of truth; seed of the P1.2 evaluation CLI).

Conventions: confusion matrix rows = true class, columns = predicted class.
Macro precision/recall/F1 = unweighted mean over classes (sklearn 'macro',
zero_division=0). AUC = one-vs-rest ROC AUC per class, macro = mean.
Loss = mean cross-entropy of the stored probabilities (no label smoothing).
Checks: CM sums to N; probabilities sum to 1; argmax(probs) == pred_label.

Usage: python audit/P0.2/scripts/metrics_from_csv.py PRED.csv [--json OUT.json]
"""
import argparse
import csv
import json

import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, roc_auc_score


def compute(path):
    rows = list(csv.DictReader(open(path)))
    classes = [k[len('prob_'):] for k in rows[0] if k.startswith('prob_')]
    y = np.array([int(r['true_label']) for r in rows])
    yp = np.array([int(r['pred_label']) for r in rows])
    P = np.array([[float(r[f'prob_{c}']) for c in classes] for r in rows])
    n, K = len(rows), len(classes)
    assert np.allclose(P.sum(1), 1, atol=1e-4), 'probabilities do not sum to 1'
    assert (P.argmax(1) == yp).all(), 'pred_label != argmax(probs)'
    assert len({r['image_id'] for r in rows}) == n, 'duplicate image_id'
    cm = confusion_matrix(y, yp, labels=list(range(K)))
    assert cm.sum() == n
    pc, rc, fc, sup = precision_recall_fscore_support(y, yp, labels=list(range(K)), zero_division=0)
    pm, rm, fm, _ = precision_recall_fscore_support(y, yp, labels=list(range(K)), average='macro', zero_division=0)
    auc = [roc_auc_score((y == k).astype(int), P[:, k]) for k in range(K)]
    loss = float(-np.log(np.clip(P[np.arange(n), y], 1e-12, None)).mean())
    return {
        'file': path, 'n': n, 'classes': classes,
        'class_support': {c: int(s) for c, s in zip(classes, sup)},
        'confusion_matrix_rows_true_cols_pred': cm.tolist(),
        'correct': int(np.trace(cm)),
        'accuracy': float(np.trace(cm) / n),
        'macro_precision': float(pm), 'macro_recall': float(rm), 'macro_f1': float(fm),
        'per_class': {c: {'precision': float(pc[k]), 'recall': float(rc[k]), 'f1': float(fc[k]),
                          'roc_auc': float(auc[k])} for k, c in enumerate(classes)},
        'macro_roc_auc': float(np.mean(auc)),
        'cross_entropy_loss': loss,
    }


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('csv')
    ap.add_argument('--json')
    a = ap.parse_args()
    m = compute(a.csv)
    s = json.dumps(m, indent=2)
    if a.json:
        open(a.json, 'w').write(s + '\n')
    print(s)
