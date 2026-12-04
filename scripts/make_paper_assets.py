"""
P4.1: regenerate every table and figure for the revised paper from saved evidence.
No number is typed by hand. Inputs are the split manifest, the per-run prediction metrics
(results/protocol_v1/), the comparison JSONs, the per-epoch training logs (runs/), and the
profiling JSONs (audit/P3.*).

  python scripts/make_paper_assets.py            # -> paper_assets/ (Markdown + LaTeX + PNG)

Run scripts/protocol_v1_results.py --split {val,test,external} first.
"""
import glob
import json
import os
import shutil
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'paper_assets'
RES = ROOT / 'results/protocol_v1'
SEEDS = [11, 22, 33, 44, 55]
CLASSES = ['benign', 'malignant', 'normal']
NAMES = {'E2_full': 'MobileFCMViTv3 (MobileViTv3-S + FCM)', 'E2_nofcm': 'MobileViTv3-S (no FCM)',
         'E1_mnv3': 'MobileNetV3-Large', 'E0_legacy': 'As-published config (legacy backbone, VOC init)',
         'E2_full_ent': 'MobileFCMViTv3 + entropy term', 'E4_nat_ce': 'natural sampler, CE',
         'E4_bal_ce': 'balanced sampler, CE', 'E4_bal_wce': 'balanced sampler, weighted CE'}
KEYS = [('macro_f1', 'Macro-F1'), ('malignant_sensitivity', 'Malig. sens.'), ('accuracy', 'Accuracy'),
        ('balanced_accuracy', 'Bal. acc.'), ('macro_roc_auc', 'Macro AUC')]


def rid(arm, s):
    return f'{arm}_seed{s:02d}_splitV3'


def j(p):
    return json.load(open(p))


def write(name, md, tex):
    (OUT / f'{name}.md').write_text(md + '\n')
    (OUT / f'{name}.tex').write_text(tex + '\n')


def table(name, caption, header, rows):
    md = f'**{caption}**\n\n| ' + ' | '.join(header) + ' |\n|' + '---|' * len(header) + '\n'
    md += '\n'.join('| ' + ' | '.join(r) + ' |' for r in rows)
    esc = lambda s: s.replace('%', r'\%').replace('±', r'$\pm$').replace('Δ', r'$\Delta$').replace('_', r'\_')
    tex = ('\\begin{table}[t]\n\\centering\n\\caption{' + esc(caption) + '}\n\\label{tab:' + name + '}\n'
           '\\resizebox{\\linewidth}{!}{\\begin{tabular}{l' + 'c' * (len(header) - 1) + '}\n\\toprule\n'
           + ' & '.join(esc(h) for h in header) + ' \\\\\n\\midrule\n'
           + '\n'.join(' & '.join(esc(c) for c in r) + ' \\\\' for r in rows)
           + '\n\\bottomrule\n\\end{tabular}}\n\\end{table}')
    write(name, md, tex)


def arm_stats(split):
    """Per arm: (summary, ci) taken from the comparison JSONs (all arms appear in at least one)."""
    st = {}
    for f in sorted(glob.glob(str(RES / split / 'comparisons/*.json'))):
        c = j(f)
        a = Path(c['arm_a'][0]).parts[-3].split('_seed')[0]
        b = Path(c['arm_b'][0]).parts[-3].split('_seed')[0]
        st.setdefault(a, (c['arm_a_summary'], c['arm_a_ci95_two_level']))
        st.setdefault(b, (c['arm_b_summary'], c['arm_b_ci95_two_level']))
    return st


def cell(s, c, k):
    return f"{100 * s[k]['mean']:.1f} ± {100 * s[k]['sd']:.1f} [{100 * c[k][0]:.1f}, {100 * c[k][1]:.1f}]"


def main():
    OUT.mkdir(exist_ok=True)
    m = j(ROOT / 'data/BUSI_split_v3.json')

    # Table 1: data
    rows = []
    for part in ('train', 'val', 'test'):
        cnt = [len(m[part][c]) for c in CLASSES]
        rows.append([part, *map(str, cnt), str(sum(cnt)), str(m['meta']['groups_per_partition'][part])])
    ex = m['meta']['n_images_excluded']
    rows.append(['excluded (cross-label groups)', '', '', '', str(ex), str(m['meta']['n_groups_excluded'])])
    table('table1_data', 'BUSI split v3: proxy-patient grouped, 70/15/15 by group (images per class)',
          ['partition', *CLASSES, 'images', 'groups'], rows)

    # Table 2: main results on v3 test (+ val for reference)
    st_t, st_v = arm_stats('test'), arm_stats('val')
    params = {}
    for arm in NAMES:
        e = sorted(glob.glob(str(ROOT / 'runs' / rid(arm, 11) / 'results/metrics_epoch_*.json')))
        if e:
            params[arm] = j(e[0]).get('params_M')
    rows = []
    for arm in ('E2_full', 'E2_nofcm', 'E1_mnv3', 'E0_legacy'):
        s, c = st_t[arm]
        p = params.get(arm)
        rows.append([NAMES[arm], f'{p:.2f}' if p else '—'] + [cell(s, c, k) for k, _ in KEYS])
    table('table2_main_test', 'Held-out v3 test set (n = 113, 113 proxy-patient groups; 64/30/19). '
          'Mean ± SD over 5 seeds [two-level 95 % CI: groups, then seeds]. Opened once, after all training.',
          ['Model', 'Params (M)'] + [h for _, h in KEYS], rows)

    # Table 3: pre-specified comparisons (test)
    rows = []
    for f in sorted(glob.glob(str(RES / 'test/comparisons/*.json'))):
        c = j(f)
        a = Path(c['arm_a'][0]).parts[-3].split('_seed')[0]
        b = Path(c['arm_b'][0]).parts[-3].split('_seed')[0]
        d = c['paired_difference_a_minus_b']
        r = [f'{a} − {b}']
        for k in ('macro_f1', 'malignant_sensitivity', 'macro_roc_auc'):
            lo, hi = d[k]['ci95_two_level_bootstrap']
            r.append(f"{100 * d[k]['mean']:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]")
        rows.append(r)
    rows.sort(key=lambda r: (not r[0].startswith('E2_full − E2_nofcm'), r[0]))
    table('table3_comparisons_test', 'Paired differences on the v3 test set (percentage points, 5 seeds, two-level '
          '95 % CI). First row = pre-specified primary comparison; all others secondary.',
          ['Comparison', 'Δ Macro-F1', 'Δ Malig. sens.', 'Δ Macro AUC'], rows)

    # Table 4: per-class, E2_full on test (mean ± SD over seeds)
    pc = {c: {k: [] for k in ('precision', 'recall_sensitivity', 'specificity', 'f1', 'roc_auc')} for c in CLASSES}
    for s in SEEDS:
        d = j(RES / 'test/runs' / f'{rid("E2_full", s)}.json')['per_class']
        for c in CLASSES:
            for k in pc[c]:
                pc[c][k].append(d[c][k])
    rows = [[c] + [f'{100 * np.mean(v):.1f} ± {100 * np.std(v, ddof=1):.1f}' for v in pc[c].values()] for c in CLASSES]
    table('table4_per_class_test', 'Per-class performance of MobileFCMViTv3 (E2_full) on the v3 test set, mean ± SD over 5 seeds',
          ['Class', 'Precision', 'Sensitivity', 'Specificity', 'F1', 'AUC'], rows)

    # Table 5: imbalance 2x2 and external
    rows = []
    for arm in ('E4_nat_ce', 'E2_full', 'E4_bal_ce', 'E4_bal_wce'):
        s, c = st_t[arm]
        rows.append([NAMES[arm] if arm != 'E2_full' else 'natural sampler, weighted CE (= E2_full)',
                     cell(s, c, 'macro_f1'), cell(s, c, 'malignant_sensitivity')])
    table('table5_imbalance_test', 'Class-imbalance 2×2 on the v3 test set (class weights from the training split)',
          ['Recipe', 'Macro-F1', 'Malig. sens.'], rows)
    st_e = arm_stats('external')
    rows = [[NAMES[a]] + [cell(*st_e[a], k) for k, _ in KEYS] for a in ('E2_full', 'E2_nofcm', 'E1_mnv3', 'E0_legacy')]
    table('table6_external', 'External evaluation on BUS-UCLM (683 images, 38 patients, Siemens ACUSON S2000; never '
          'used for training or selection). CIs resample patients, then seeds.', ['Model'] + [h for _, h in KEYS], rows)

    # Table 7: efficiency
    p1 = j(ROOT / 'audit/P3.1/profile_server_cpu.json')['results']
    p3 = j(ROOT / 'audit/P3.3/profile_server_cpu.json')['results']
    rows = []
    for r in p3:
        rows.append([f"MobileFCMViTv3 {r['variant']}", str(r['threads']), f"{r['model_size_mb']:.1f}",
                     f"{r['inference']['median_ms']:.1f} / {r['inference']['p95_ms']:.1f}",
                     f"{r['end_to_end']['median_ms']:.1f} / {r['end_to_end']['p95_ms']:.1f}"])
    for r in p1:
        if r['model'] == 'mnv3' and r['variant'] == 'fp32':
            rows.append([f"MobileNetV3-L fp32", str(r['threads']), f"{r['model_size_mb']:.1f}",
                         f"{r['inference']['median_ms']:.1f} / {r['inference']['p95_ms']:.1f}",
                         f"{r['end_to_end']['median_ms']:.1f} / {r['end_to_end']['p95_ms']:.1f}"])
    table('table7_efficiency_server_cpu', 'Pipeline latency on a server CPU (AMD EPYC 9354, ONNX Runtime; median / p95 ms; '
          'end-to-end = decode + preprocess + inference + postprocess). NOT phone latency.',
          ['Model / variant', 'Threads', 'Size (MB)', 'Inference', 'End-to-end'], rows)

    # Figure: test confusion matrix summed over the 5 E2_full seeds
    cm = sum(np.array(j(RES / 'test/runs' / f'{rid("E2_full", s)}.json')['confusion_matrix_rows_true_cols_pred']) for s in SEEDS)
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    norm = cm / cm.sum(1, keepdims=True)
    ax.imshow(norm, cmap='Blues', vmin=0, vmax=1)
    for i in range(3):
        for k in range(3):
            ax.text(k, i, f'{cm[i, k]}\n({100 * norm[i, k]:.0f}%)', ha='center', va='center',
                    color='white' if norm[i, k] > 0.5 else 'black', fontsize=9)
    ax.set_xticks(range(3), CLASSES), ax.set_yticks(range(3), CLASSES)
    ax.set_xlabel('Predicted'), ax.set_ylabel('True')
    ax.set_title('v3 test, MobileFCMViTv3, 5 seeds pooled\n(5 × 113 predictions; row-normalised)', fontsize=9)
    fig.tight_layout(), fig.savefig(OUT / 'fig_confusion_test.png', dpi=200), plt.close(fig)

    # Figure: training curves (val macro-F1, train loss) for E2_full and E2_nofcm, all seeds
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    for arm, col in (('E2_full', 'C0'), ('E2_nofcm', 'C1')):
        for s in SEEDS:
            ep = [j(f) for f in sorted(glob.glob(str(ROOT / 'runs' / rid(arm, s) / 'results/metrics_epoch_*.json')))]
            x = [e['epoch'] for e in ep]
            ax[0].plot(x, [e['train_loss'] for e in ep], color=col, alpha=.5, lw=.8, label=arm if s == 11 else None)
            ax[1].plot(x, [e['val_f1'] for e in ep], color=col, alpha=.5, lw=.8, label=arm if s == 11 else None)
    ax[0].set_title('Training loss'), ax[1].set_title('Validation macro-F1 (training-time, AMP)')
    for a in ax:
        a.set_xlabel('epoch'), a.legend(fontsize=8)
    fig.tight_layout(), fig.savefig(OUT / 'fig_training_curves.png', dpi=200), plt.close(fig)

    # Figure: FCM membership maps (from P2.2) and split figure
    for src in glob.glob(str(ROOT / 'audit/P2.2/figures/membership_E2_full_seed22_splitV3.png')):
        shutil.copy(src, OUT / 'fig_fcm_membership_E2_full_seed22.png')

    inputs = sorted(set(glob.glob(str(RES / '*/comparisons/*.json')) + glob.glob(str(RES / '*/runs/*.json'))))
    (OUT / 'PROVENANCE.md').write_text(
        '# Provenance\n\nGenerated by `scripts/make_paper_assets.py`. Inputs: `data/BUSI_split_v3.json`, '
        f'{len(inputs)} JSON files under `results/protocol_v1/`, per-epoch logs under `runs/`, '
        '`audit/P3.1/profile_server_cpu.json`, `audit/P3.3/profile_server_cpu.json`, `audit/P2.2/figures/`.\n')
    print('\n'.join(sorted(os.listdir(OUT))))


if __name__ == '__main__':
    main()
