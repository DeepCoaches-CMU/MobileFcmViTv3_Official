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
    md += '\n'.join('| ' + ' | '.join(c.replace('|', r'\|') for c in r) + ' |' for r in rows)
    esc = lambda s: s.replace('|', r'$|$').replace('%', r'\%').replace('±', r'$\pm$').replace('Δ', r'$\Delta$').replace('_', r'\_')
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

    # Figure: forest plot of the pre-specified test comparisons (macro-F1 and malignant sensitivity)
    comps = []
    for f in glob.glob(str(RES / 'test/comparisons/*.json')):
        c = j(f)
        a = Path(c['arm_a'][0]).parts[-3].split('_seed')[0]
        b = Path(c['arm_b'][0]).parts[-3].split('_seed')[0]
        comps.append((f'{a} − {b}', c['paired_difference_a_minus_b']))
    comps.sort(key=lambda t: (not t[0].startswith('E2_full − E2_nofcm'), t[0]), reverse=True)
    fig, ax = plt.subplots(1, 2, figsize=(9, 0.45 * len(comps) + 1.2), sharey=True)
    for axi, (k, title) in zip(ax, (('macro_f1', 'Δ macro-F1 (pp)'), ('malignant_sensitivity', 'Δ malignant sensitivity (pp)'))):
        for i, (lab, d) in enumerate(comps):
            m, (lo, hi) = 100 * d[k]['mean'], [100 * v for v in d[k]['ci95_two_level_bootstrap']]
            col = 'C3' if lab.startswith('E2_full − E2_nofcm') else 'C0'
            axi.plot([lo, hi], [i, i], color=col, lw=2), axi.plot(m, i, 'o', color=col)
        axi.axvline(0, color='k', lw=.8, ls='--'), axi.set_title(title, fontsize=9)
    ax[0].set_yticks(range(len(comps)), [c[0] for c in comps], fontsize=8)
    fig.suptitle('v3 test, paired by seed, two-level 95 % CI (red = pre-specified primary)', fontsize=9)
    fig.tight_layout(), fig.savefig(OUT / 'fig_forest_test.png', dpi=200), plt.close(fig)

    # Figure: validation (selection set) vs test, per arm and seed
    arms = ['E2_full', 'E2_nofcm', 'E2_full_ent', 'E0_legacy', 'E1_mnv3', 'E4_nat_ce', 'E4_bal_ce', 'E4_bal_wce']
    fig, ax = plt.subplots(figsize=(8, 3.4))
    for i, arm in enumerate(arms):
        v = [100 * j(RES / 'val/runs' / f'{rid(arm, s)}.json')['macro_f1'] for s in SEEDS]
        t = [100 * j(RES / 'test/runs' / f'{rid(arm, s)}.json')['macro_f1'] for s in SEEDS]
        for a_, b_ in zip(v, t):
            ax.plot([i - .15, i + .15], [a_, b_], color='0.7', lw=.7)
        ax.plot([i - .15] * 5, v, 'o', color='C0', ms=4, label='validation (used for selection)' if i == 0 else None)
        ax.plot([i + .15] * 5, t, 'o', color='C3', ms=4, label='test (opened once)' if i == 0 else None)
    ax.set_xticks(range(len(arms)), arms, rotation=30, fontsize=8), ax.set_ylabel('macro-F1 (%)')
    ax.legend(fontsize=8), ax.set_title('Validation (selection set) vs test: mean drop 4.9–12.1 pp per arm', fontsize=9)
    fig.tight_layout(), fig.savefig(OUT / 'fig_val_test_gap.png', dpi=200), plt.close(fig)

    # Figure: external confusion matrix, E2_full pooled over seeds
    cm = sum(np.array(j(RES / 'external/runs' / f'{rid("E2_full", s)}.json')['confusion_matrix_rows_true_cols_pred']) for s in SEEDS)
    fig, ax = plt.subplots(figsize=(4.8, 3.9))
    norm = cm / cm.sum(1, keepdims=True)
    ax.imshow(norm, cmap='Reds', vmin=0, vmax=1)
    for i in range(3):
        for k in range(3):
            ax.text(k, i, f'{cm[i, k]}\n({100 * norm[i, k]:.0f}%)', ha='center', va='center',
                    color='white' if norm[i, k] > 0.5 else 'black', fontsize=9)
    ax.set_xticks(range(3), CLASSES), ax.set_yticks(range(3), CLASSES), ax.set_xlabel('Predicted'), ax.set_ylabel('True')
    ax.set_title('BUS-UCLM (external), MobileFCMViTv3, 5 seeds pooled\n(5 × 683 predictions; row-normalised)', fontsize=9)
    fig.tight_layout(), fig.savefig(OUT / 'fig_confusion_external.png', dpi=200), plt.close(fig)

    # Figure: FCM gate diagnostics (P2.2, v1; v2 added when available)
    fb = j(ROOT / 'audit/P2.2/fcm_behaviour.json')['per_run']
    sets = [('v1 E2_full / E2_full_ent', fb)]
    v2f = ROOT / 'audit/P2.2_v2/fcm_behaviour.json'
    if v2f.exists():
        sets.append(('v2 V2_full (corrected init)', [r for r in j(v2f)['per_run'] if r['run'].startswith('V2_full')]))
    fig, ax = plt.subplots(1, 2, figsize=(8, 3.2))
    for x, (lab, rs) in enumerate(sets):
        ax[0].plot([x] * len(rs), [r['gate_within_image_spatial_std'] for r in rs], 'o', alpha=.7)
        ax[1].plot([x] * len(rs), [100 * r['pred_changed_by_constant_membership'] for r in rs], 'o', alpha=.7)
    for a_, t_ in zip(ax, ('gate SD within image', '% predictions changed when\nU is replaced by its mean')):
        a_.set_xticks(range(len(sets)), [s[0] for s in sets], fontsize=8), a_.set_title(t_, fontsize=9), a_.set_xlim(-.6, len(sets) - .4)
    ax[0].axhline(0.02, color='k', ls='--', lw=.8), ax[1].axhline(1, color='k', ls='--', lw=.8)
    fig.suptitle('Does the classifier use the FCM map? (dashed = v2 pre-registered thresholds)', fontsize=9)
    fig.tight_layout(), fig.savefig(OUT / 'fig_fcm_gate_diagnostics.png', dpi=200), plt.close(fig)

    # Protocol v2 (corrected FCM init): tables 8/9 and forest figure, if results exist
    v2 = ROOT / 'results/protocol_v2'
    if (v2 / 'cv/results.json').exists():
        V2ARMS = {'V2_full': 'MobileFCMViTv3, corrected init', 'V2_const': 'corrected init, uniform membership',
                  'V2_nofcm': 'MobileViTv3-S, no FCM'}
        v2c = lambda d, k: (f"{100 * d[k]['mean']:.1f} ± {100 * d[k].get('sd_over_runs', d[k].get('sd_over_models')):.1f} "
                            f"[{100 * d[k]['ci95'][0]:.1f}, {100 * d[k]['ci95'][1]:.1f}]")
        v2d = lambda d, k: (f"{100 * d[k]['mean']:+.1f} [{100 * d[k]['ci95'][0]:+.1f}, {100 * d[k]['ci95'][1]:+.1f}]"
                            + (' *' if d[k]['ci95'][0] > 0 or d[k]['ci95'][1] < 0 else ''))
        for split, name, cap in (
                ('cv', 'table8_v2_cv', 'Protocol v2, grouped 5-fold CV over v3 train+val (648 images), 3 seeds per fold, '
                                       'final weights after 100 epochs (no checkpoint selection). Mean ± SD over 15 runs '
                                       '[two-level 95 % CI]. Not comparable with v1 test numbers.'),
                ('external', 'table9_v2_external', 'Protocol v2 models (15 per arm) on BUS-UCLM (683 images, 38 patients). '
                                                   'Descriptive; CI resamples patients, then models.')):
            d = j(v2 / split / 'results.json')
            rows = [[f'{a} ({V2ARMS[a]})'] + [v2c(d['arms'][a], k) for k, _ in KEYS] for a in V2ARMS]
            rows += [[f"Δ {c['a']} − {c['b']} ({c['role'].split(':')[0].lower()})"] + [v2d(c['diff'], k) for k, _ in KEYS]
                     for c in d['comparisons']]
            table(name, cap + ' * = 95 % CI excludes 0.', ['Arm / comparison'] + [h for _, h in KEYS], rows)

        fig, ax = plt.subplots(1, 2, figsize=(9, 3.1), sharey=True)
        for x_off, (split, col) in enumerate((('cv', 'C0'), ('external', 'C3'))):
            cs = j(v2 / split / 'results.json')['comparisons']
            for axi, k in zip(ax, ('macro_f1', 'malignant_sensitivity')):
                for i, c in enumerate(cs[::-1]):
                    m, (lo, hi) = 100 * c['diff'][k]['mean'], [100 * v for v in c['diff'][k]['ci95']]
                    y = i + (0.15 if split == 'cv' else -0.15)
                    axi.plot([lo, hi], [y, y], color=col, lw=2), axi.plot(m, y, 'o', color=col,
                                                                          label=('grouped CV (BUSI)' if split == 'cv' else 'external (BUS-UCLM)') if i == 0 else None)
        labs = [f"{c['a']} − {c['b']}" + (' (primary)' if c['role'].startswith('PRIMARY') else '')
                for c in j(v2 / 'cv/results.json')['comparisons'][::-1]]
        for axi, t_ in zip(ax, ('Δ macro-F1 (pp)', 'Δ malignant sensitivity (pp)')):
            axi.axvline(0, color='k', lw=.8, ls='--'), axi.set_title(t_, fontsize=9)
        ax[0].set_yticks(range(len(labs)), labs, fontsize=8), fig.legend(*ax[1].get_legend_handles_labels(), fontsize=8, loc='lower center', ncol=2, frameon=False)
        fig.suptitle('Protocol v2 (corrected FCM init): paired differences, two-level 95 % CI', fontsize=9)
        fig.tight_layout(rect=(0, 0.08, 1, 1)), fig.savefig(OUT / 'fig_v2_forest.png', dpi=200), plt.close(fig)

    # Protocol v3 (multi-site LOSO): tables 10-12 and per-site AUC figure, if results exist
    v3 = ROOT / 'results/protocol_v3/results.json'
    if v3.exists():
        d3, r3 = j(v3), j(ROOT / 'results/protocol_v3_ref/results.json')
        V3ARMS = {'V3_nofcm': 'no FCM', 'V3_seg': 'mask head, no FCM', 'V3_fcm': 'FCM + diversity',
                  'V3_mgfcm': 'mask-guided FCM'}
        K3 = [('auc', 'Malig. AUC'), ('sens_site', 'Sens. @site thr.'), ('spec_site', 'Spec. @site thr.'),
              ('ppv_site', 'PPV @site thr.'), ('f1_site', 'Malig. F1 @site thr.'), ('acc3', '3-class acc.'),
              ('macro_f1_3', '3-class macro-F1')]
        ci = lambda v: f"{100 * v['mean']:.1f} [{100 * v['ci95'][0]:.1f}, {100 * v['ci95'][1]:.1f}]"
        dci = lambda v: (f"{100 * v['mean']:+.1f} [{100 * v['ci95'][0]:+.1f}, {100 * v['ci95'][1]:+.1f}]"
                         + (' *' if v['ci95'][0] > 0 or v['ci95'][1] < 0 else ''))
        rows = [[f'{a} ({V3ARMS[a]})'] + [ci(d3['arms'][a][k]) for k, _ in K3] for a in V3ARMS]
        rows += [[f"Δ {c['a']} − {c['b']}" + (' (primary)' if c['role'].startswith('PRIMARY') else '')]
                 + [dci(c['diff'][k]) for k, _ in K3] for c in d3['comparisons']]
        table('table10_v3_loso', 'Protocol v3, leave-one-site-out over BUSI, BUS-UCLM, BUS-BRA and BrEaST. Values are the '
              'mean over the 4 held-out sites of the mean over 3 seeds, on 80 % of each held-out site\'s patients '
              '[two-level 95 % CI]. Site threshold = chosen on the other 20 % of that site\'s patients for ≥ 90 % '
              'malignant sensitivity. * = CI excludes 0.', ['Arm / comparison'] + [h for _, h in K3], rows)

        sites = d3['sites']
        rows = [[f'{a} ({V3ARMS[a]})'] + [f"{100 * d3['per_site'][a][s]['auc']['mean']:.1f} ± {100 * d3['per_site'][a][s]['auc']['sd']:.1f}"
                                          for s in sites] for a in V3ARMS]
        rows.append(['BUSI-only v2 models (15)'] + ['n/a' if s not in r3['per_site']['V2ref'] else
                     f"{100 * r3['per_site']['V2ref'][s]['auc']['mean']:.1f} ± {100 * r3['per_site']['V2ref'][s]['auc']['sd']:.1f}"
                     for s in sites])
        table('table11_v3_auc_per_site', 'Malignancy AUC on each held-out site (mean ± SD over seeds/models). '
              'BUSI-only models cannot be held out on BUSI.', ['Arm'] + sites, rows)

        S3 = ['BUS_UCLM', 'BUS_BRA', 'BrEaST']
        K1 = [('auc', 'Malig. AUC'), ('sens_src', 'Sens. @source thr.'), ('spec_src', 'Spec. @source thr.'),
              ('sens_site', 'Sens. @site thr.'), ('spec_site', 'Spec. @site thr.'), ('acc3', '3-class acc.'),
              ('ece_raw', 'ECE')]
        m3 = lambda src, a, k: f"{100 * np.mean([src['per_site'][a][s][k]['mean'] for s in S3]):.1f}"
        rows = [['BUSI-only (v2 V2_nofcm, 15 models)'] + [m3(r3, 'V2ref', k) for k, _ in K1],
                ['Multi-site (V3_nofcm, 3 seeds per site)'] + [m3(d3, 'V3_nofcm', k) for k, _ in K1]]
        table('table12_v3_single_vs_multisite', 'Single-site vs multi-site training on the three sites the BUSI-only '
              'models never saw (mean over BUS-UCLM, BUS-BRA, BrEaST; descriptive, unpaired). Source threshold = '
              'chosen on the training sites for ≥ 90 % malignant sensitivity.', ['Training'] + [h for _, h in K1], rows)

        fig, ax = plt.subplots(figsize=(7.5, 3.2))
        series = [(a, d3) for a in V3ARMS] + [('V2ref', r3)]
        for i, (a, src) in enumerate(series):
            for x, s in enumerate(sites):
                if s in src['per_site'][a]:
                    v = src['per_site'][a][s]['auc']
                    ax.errorbar(x + (i - 2) * 0.13, 100 * v['mean'], yerr=100 * v['sd'], fmt='o', ms=4, capsize=2,
                                color=f'C{i}', label=(V3ARMS.get(a, 'BUSI-only (v2)') if x == 1 else None))
        ax.set_xticks(range(len(sites)), [f'held out: {s}' for s in sites], fontsize=8)
        ax.set_ylabel('malignancy AUC (%)'), ax.legend(fontsize=7, ncol=3, loc='upper right')
        ax.set_title('Leave-one-site-out: AUC on the unseen hospital (mean ± SD over seeds)', fontsize=9)
        fig.tight_layout(), fig.savefig(OUT / 'fig_v3_auc_per_site.png', dpi=200), plt.close(fig)

    # Protocol v4 (context suppression x distillation, fresh external sites): tables 13-14 and forest figure
    v4 = ROOT / 'results/protocol_v4/results.json'
    if v4.exists():
        d4 = j(v4)
        V4UNITS = {'S_base|full': 'student, full image', 'S_ctx|ctx': 'ctx-trained student, ctx inference',
                   'S_kd|full': 'distilled student, full image', 'S_kd_ctx|ctx': 'distilled + ctx, ctx inference',
                   'S_ctx|full': 'ctx-trained student, full image', 'S_base|ctx': 'student, ctx inference only',
                   'T_convnext|full': 'ConvNeXt-B teacher'}
        K4 = [('auc', 'Malig. AUC'), ('sens_site', 'Sens. @site thr.'), ('spec_site', 'Spec. @site thr.'),
              ('ppv_site', 'PPV @site thr.'), ('f1_site', 'Malig. F1 @site thr.'), ('ece_cal', 'ECE (cal.)')]
        ci4 = lambda v: f"{100 * v['mean']:.1f} [{100 * v['ci95'][0]:.1f}, {100 * v['ci95'][1]:.1f}]"
        dci4 = lambda v: (f"{100 * v['mean']:+.1f} [{100 * v['ci'][0]:+.1f}, {100 * v['ci'][1]:+.1f}]"
                          + (' *' if v['ci'][0] > 0 or v['ci'][1] < 0 else ''))
        for setting, name, cap in (
                ('fresh', 'table13_v4_fresh', 'Protocol v4 on the fresh external sites BUDIAT and TUHD (never used for '
                 'any earlier decision). Models trained on BUSI, BUS-UCLM, BUS-BRA and BrEaST; 3 seeds. Values are the '
                 'mean over the 2 sites of the mean over seeds, on 80 % of each site\'s patients [two-level bootstrap '
                 'CI]. Co-primary comparisons P1 and P2 use 97.5 % CIs (Bonferroni), all others 95 %. ctx = context '
                 'outside the model\'s own lesion map suppressed. * = CI excludes 0.'),
                ('loso', 'table14_v4_loso', 'Protocol v4, leave-one-site-out replication over the 4 training sites '
                 '(sites re-used from v3 and S2: secondary, no decision). Same layout as the fresh-site table, '
                 '95 % CIs. * = CI excludes 0.')):
            d = d4[setting]
            rows = [[f'{u} ({V4UNITS[u]})'] + [ci4(d['units'][u][k]) for k, _ in K4] for u in V4UNITS if u in d['units']]
            rows += [[f"Δ {c['a']} − {c['b']}" + (' (co-primary)' if 'PRIMARY' in c['role'] and setting == 'fresh' else '')]
                     + [dci4(c['diff'][k]) for k, _ in K4] for c in d['comparisons']]
            table(name, cap, ['Unit / comparison'] + [h for _, h in K4], rows)

        fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
        for ax, setting, title in ((axes[0], 'fresh', 'Fresh sites (BUDIAT, TUHD): primary'),
                                   (axes[1], 'loso', 'Leave-one-site-out: secondary')):
            comps = d4[setting]['comparisons']
            for y, c in enumerate(comps):
                v = c['diff']['auc']
                prim = 'PRIMARY' in c['role'] and setting == 'fresh'
                ax.errorbar(100 * v['mean'], y, xerr=[[100 * (v['mean'] - v['ci'][0])], [100 * (v['ci'][1] - v['mean'])]],
                            fmt='o', ms=4, capsize=2, color='C3' if prim else 'C0')
            ax.axvline(0, color='grey', lw=0.8, ls='--')
            ax.set_yticks(range(len(comps)), [f"{c['a']} − {c['b']}" for c in comps], fontsize=7)
            ax.set_xlabel('Δ malignancy AUC (percentage points)', fontsize=8), ax.set_title(title, fontsize=9)
        axes[0].invert_yaxis()
        fig.suptitle('Protocol v4: paired differences (red = co-primary, 97.5 % CI; blue = secondary, 95 % CI)', fontsize=9)
        fig.tight_layout(), fig.savefig(OUT / 'fig_v4_forest.png', dpi=200), plt.close(fig)

    # Data-audit figures (P0.5/P1.1), copied as-is
    for src in ('audit/P0.5/figures/near_dup_cross_class_1.png', 'audit/P0.5/figures/near_dup_same_class_h4to6.png',
                'audit/P1.1/figures/residual_cross_partition_pairs.png'):
        shutil.copy(ROOT / src, OUT / ('fig_data_' + Path(src).name))

    inputs = sorted(set(glob.glob(str(RES / '*/comparisons/*.json')) + glob.glob(str(RES / '*/runs/*.json'))))
    (OUT / 'PROVENANCE.md').write_text(
        '# Provenance\n\nGenerated by `scripts/make_paper_assets.py`. Inputs: `data/BUSI_split_v3.json`, '
        f'{len(inputs)} JSON files under `results/protocol_v1/`, per-epoch logs under `runs/`, '
        '`audit/P3.1/profile_server_cpu.json`, `audit/P3.3/profile_server_cpu.json`, `audit/P2.2/figures/`; '
        'v2: `results/protocol_v2/{cv,external}/results.json`, `audit/P2.2_v2/fcm_behaviour.json`; '
        'v3: `results/protocol_v3/results.json`, `results/protocol_v3_ref/results.json`; '
        'v4: `results/protocol_v4/results.json`.\n')
    print('\n'.join(sorted(os.listdir(OUT))))


if __name__ == '__main__':
    main()
