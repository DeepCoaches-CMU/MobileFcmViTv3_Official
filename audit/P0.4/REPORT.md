# P0.4 — Checkpoint lineage and test-set influence

Owner: John Dalton Gibson · 2026-11-30 · Inputs frozen in P0.1 · Code: `scripts/build_lineage.py`

**Status: Done.** Every W&B run (117) and every `model_best` checkpoint on disk (38) has a
lineage row with its initial weights, evaluation split, selection rule and verdict. **No
existing run qualifies as confirmatory evidence.** Everything the paper or report needs must
be rerun under the locked protocol (P1.3).

## Files

| File | Contents |
|---|---|
| `run_lineage.csv` | One row per W&B run: experiment, commit, seed, initial weights and their BUSI exposure, evaluation split, selection set, whether the run came after the first test look, verdict and reason. |
| `checkpoint_lineage.csv` | One row per checkpoint on disk: frozen SHA-256, epoch, best validation top-1, optimizer steps per epoch (a fingerprint of training-set size), producing W&B run, verdict. |
| `split_overlap.json` | Membership of the v2 train/val/test images in the old April split. |
| `SHA256SUMS` | Hashes of the above. |

## Verdict categories

| Verdict | Runs | Meaning |
|---|---|---|
| RETIRE | 75 | Old 624/156 split, or BUS-UCLM mixed into training. Metrics are on the selection set. Do not cite. |
| INVALID (leak) | 5 | July k-fold initialised from tune_01 v2, whose training data contains each fold's validation images. |
| TEST-INFLUENCED | 7 | Config created after the first v2-test look (tune_07, tune_09, tune_10, tune_11). The v2 test set can't be used as untouched for these ideas. |
| EXPLORATORY | 23 | v2 split, validation-selected, single seed or 3 seeds, with no test influence on design. Usable to choose what to rerun; not evidence. |
| IGNORE | 7 | Crashed or aborted runs with no evaluation logged. |

"Safe to compare" applies only to **EXPLORATORY rows with the same initial weights and the
same split**, and only as exploratory evidence. Even there, the July ablations differ in
epochs, learning rate and regularisation (P2.3), so they are not matched
comparisons.

## Lineage chains

```
APRIL 2026, old split (624 train / 156 val, no test). All selection on the 156 images.
  VOC seg ckpt ─► tune_01_lr_aug  (lra75jab, ep148, 92.31)          → tune_01_lr_aug_oldsplit/
                   ├─► tune_02_extend (l8392qti, ep18, 92.95)       → tune_02_extend_oldsplit/
                   ├─► tune_06_regdrop (+BUS-UCLM; qnyrbogd)        → tune_06_regdrop_oldsplit/
                   └─► tune_05_augmix (z6w63b7e, ep65, 92.95)       → tune_05_augmix_oldsplit/
                          ├─► HEADLINE (2z1ie560, ep0, 92.95)       → checkpoints/mobilefcmvitv3_s_BUSI/  [paper]
                          └─► April ablations "_pretrained", no_mixup, no_classweights, dropout_0.3,
                              no_smoothing (C5: warm-started from a converged model; outputs
                              overwritten 2026-07-21; W&B summaries only)
  VOC ─► tune_03_seed2, tune_04_focal;  scratch ─► full_fcm_scratch, no_fcm_scratch

JULY 2026, v2 split (544 / 115 / 119, deduplicated). Selection on the 115 val images.
  VOC ─► July ablations (07-21; single seed; no-FCM config differs from full-FCM)  → ablation_results/
  scratch ─► fcm_only (best at ep0, 26.96 = predicts one class), mobilevitv3_only, *_scratch
  VOC ─► tune_01 v2 (fmb2g3el, ep111, 88.70) → tuning/tune_01_lr_aug/   ready 07-22 10:35
           └─► tune_05 v2 (5vp6n0ir, ep23, 89.57) + seeds 42/123/7 (best at ep 0/25/3)
                 ══ FIRST TEST LOOK 07-22 19:58: 81.51 % on 119 test; BUS-UCLM 53.29 % ══
                 ├─ 07-23 08:36  TTA on test (81.51 %)
                 ├─ tune_07 balanced sampler (designed for test normal recall) → test 07-23 08:50 (81.51 %)
                 ├─ tune_08 k-fold: tune_01 init (LEAK, 95–96 %) → rerun from VOC (84.67 ± 4.00)
                 ├─ tune_09 ImageNet backbone; tune_02/03/04/06 reruns (07-23)
                 └─ SEPT: tune_10 (aug fix), tune_11 cost-sensitive ×4 (motivated by test errors)
```

The steps-per-epoch fingerprint stored in each optimizer state confirms every assignment:
about 19.0 steps/epoch means 624 training images (April), about 17.0 means 544 (v2), and
about 16.0 means the k-fold folds. tune_01 v2 restarted from the VOC weights. It was not
resumed from April, since its step count is exactly 17 × 112.

## Findings that affect later tasks

1. **The headline model was selected twice on the same 156 images** (tune_05 epoch 65, then
   headline epoch 0), and it reports on them too. Retired in P0.2.
2. **v2 test overlaps the April training data.** 94 of the 119 v2 test images were in the
   April training set and 25 were in the April validation set (`split_overlap.json`). No
   April-lineage weights may ever be scored on v2 test. The recipe behind tune_05
   (hyperparameters, augmentation) was chosen in April on a validation set that contains 25
   of today's test images. This is weak selection influence; record it as a limitation.
3. **Validation is used twice in the July chain.** tune_05 v2 starts from tune_01 v2, which
   was already selected on v2 val, and is then re-selected on v2 val. The best epochs are 0,
   3, 23 and 25, so "tune_05" is largely tune_01 plus a few epochs. Rerun comparisons need a
   common initial checkpoint with no BUSI exposure (VOC, as in `ablation_base.yaml`).
4. **The v2 test set has been looked at several times**: tune_05 (07-22), tune_05 with TTA
   (07-23), tune_07 (07-23), and the error analysis behind tune_11 (Sept). The v2 test split
   is therefore **no longer an untouched test set.** P1.1/P1.3 must either build a new split
   or state explicitly that v2-test is "previously viewed" and treat results on it as
   confirmatory only for configs fixed before 07-22 19:58.
5. **The July k-fold leak** (5 runs) was caught and rerun from VOC. Those 5 are INVALID; the
   VOC reruns are EXPLORATORY (image-level folds, single seed).
6. **FCM-only (July) never learned.** Its best checkpoint is at epoch 0 with 26.96 %, which is
   predicting one class. The 73.04-vs-26.96 backbone comparison compares against a failed
   run, not a trained FCM-only model.

## Test-set access log (enter in the Decision Log)

| When (local) | What touched v2 test | Influence on later work |
|---|---|---|
| 2026-07-22 19:58 | tune_05 v2 → 81.51 % (`test_results/tune_05_augmix/`) | First look. Legitimate only for configs fixed before it. |
| 2026-07-23 08:36 | tune_05 TTA → 81.51 % (`test_results/tune_05_augmix_tta_test.json`) | Second look at the same model |
| 2026-07-23 08:50 | tune_07 → 81.51 % (`test_results/tune_07_balanced_sampler/`) | tune_07 designed after the first look |
| 2026-09-05 | tune_10, tune_11 designed from test error analysis | Not test-evaluated, but test-informed |

## Acceptance criteria

- [x] A lineage table exists for every checkpoint and run, giving initial weights, split, selection rule and producing run.
- [x] Every test-set influence on selection or design is identified and dated.
- [x] Runs are sorted into safe-to-compare (EXPLORATORY, same init and split) and needs-rerun (all others; nothing is confirmatory).

## Consequences

- P1.1: decide between a fresh split and declaring v2-test "previously viewed" (finding 4).
- P2.1/P2.3: initialise every arm from the VOC checkpoint with identical configs, ≥ 5 seeds.
- P4.4: the limitations section must state findings 2 and 4.
