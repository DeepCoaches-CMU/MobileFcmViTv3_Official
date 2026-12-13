# Protocol v2: corrected FCM initialisation (pre-registered)

**Status:** DONE 2026-12-04 (uncommitted). Pre-registration: `protocol/v2/Protocol_v2.md`, locked
by `protocol/v2/LOCK.sha256` before the runs. The analysis follows its §5 unchanged.

**Verdict, using the pre-registered rule: corrected implementation, still no detectable benefit.**
The claim "the corrected FCM helps" needs both (a) and (b). Neither holds:
- (a) the primary macro-F1 CI includes 0;
- (b) the mechanism check fails in 15/15 models.

## What was run

| | |
|---|---|
| Fix | `fcm_fix_init: true` re-applies the zero-init of `fcm_fusion.proj` after `_init_weights()`, so the gate starts at exactly 1 + σ(0) = 1.5 everywhere and must learn to use U |
| Arms | V2_full (fixed init), V2_const (fixed init, U replaced by uniform 1/K), V2_nofcm (no FCM branch) |
| Design | grouped 5-fold CV over v3 train+val (648 images; folds `datasets/BUSI_split_v3_kfold`), 3 seeds (11/22/33) per fold, 45 runs |
| Training | base_v1 recipe; fixed 100 epochs, no early stopping, **no checkpoint selection** (final raw weights); deterministic kernels |
| Scoring | each fold's held-out groups (CV); BUS-UCLM, 683 images / 38 patients (external, descriptive) |
| Test set | **not opened.** v2 never touches the v3 test split |
| Jobs | Slurm array 11389068, 45/45 COMPLETED, about 5.4 GPU-hours (L40S, A6000, L40, A100 80GB, RTX 6000 Ada). Mechanism probe: job 11389709 |
| Numbers | `scripts/protocol_v2_results.py` → `results/protocol_v2/{cv,external}/`; `scripts/analyze_fcm.py` → `audit/P2.2_v2/fcm_behaviour.json` |

## Primary endpoint: V2_full − V2_nofcm, grouped CV

Mean ± SD over 15 runs [two-level bootstrap 95 % CI: seeds, then proxy-patient groups within
folds; 2000 replicates; seed 20261202].

| arm | macro-F1 | malignant sens. | accuracy | balanced acc. | macro AUC |
|---|---|---|---|---|---|
| V2_full | 81.6 ± 3.1 [76.9, 85.0] | 87.3 ± 8.1 [81.5, 92.3] | 82.8 ± 2.8 [79.0, 86.4] | 82.7 ± 2.9 [78.7, 86.1] | 93.4 ± 1.7 [91.1, 95.5] |
| V2_const | 81.0 ± 3.5 [76.3, 84.4] | 86.7 ± 8.7 [80.9, 91.6] | 82.3 ± 3.1 [78.5, 85.8] | 81.8 ± 3.4 [77.7, 85.4] | 93.3 ± 1.7 [90.9, 95.4] |
| V2_nofcm | 79.5 ± 3.9 [74.7, 83.1] | 84.4 ± 9.0 [78.3, 89.8] | 81.1 ± 3.5 [77.6, 84.5] | 80.1 ± 4.0 [76.0, 83.8] | 92.7 ± 1.8 [90.4, 94.9] |

| comparison | Δ macro-F1 | Δ malignant sens. | Δ balanced acc. | Δ macro AUC |
|---|---|---|---|---|
| **V2_full − V2_nofcm (primary)** | **+2.1 [−0.5, +4.8]** (11/15 pairs) | **+2.9 [+0.3, +5.8]** (10/15) | +2.6 [+0.2, +5.1] | +0.7 [−0.4, +1.7] |
| V2_full − V2_const (secondary) | +0.6 [−0.6, +1.9] | +0.6 [−1.0, +2.2] | +0.8 [−0.5, +2.2] | +0.1 [−0.6, +0.9] |
| V2_const − V2_nofcm (secondary) | +1.5 [−1.1, +4.1] | +2.3 [−0.6, +5.4] | +1.8 [−0.9, +4.4] | +0.6 [−0.5, +1.7] |

Per fold, macro-F1 (mean over seeds; per-seed values in brackets):

| fold | V2_full | V2_const | V2_nofcm | Δ full − nofcm |
|---|---|---|---|---|
| 0 | 78.5 (79.2, 79.7, 76.5) | 77.1 (79.1, 78.3, 74.1) | 74.5 (77.4, 73.5, 72.5) | +4.0 |
| 1 | 80.1 (82.0, 79.3, 79.1) | 79.4 (80.7, 78.4, 79.1) | 77.3 (77.0, 78.6, 76.4) | +2.8 |
| 2 | 85.1 (86.6, 83.4, 85.1) | 84.4 (84.4, 83.4, 85.5) | 82.6 (83.6, 83.8, 80.3) | +2.5 |
| 3 | 83.9 (84.3, 82.6, 84.8) | 83.9 (84.3, 83.4, 83.9) | 83.0 (79.0, 84.0, 85.9) | +0.9 |
| 4 | 80.5 (82.8, 76.4, 82.4) | 80.2 (82.8, 75.3, 82.4) | 80.4 (82.2, 79.1, 79.9) | +0.1 |

**Reading:**
- (a) is not met: the macro-F1 CI includes 0.
- The co-primary malignant sensitivity CI excludes 0 (+2.9 [+0.3, +5.8]), but the decision rule
  requires (a). This is one of two co-primary metrics, with no multiplicity correction, and its
  lower bound is close to 0. Report it as a nominal signal, not as evidence that FCM helps.
- The secondary comparisons were to be interpreted only if the primary was positive. They are
  reported for completeness only. V2_full and V2_const are nearly indistinguishable
  (+0.6 [−0.6, +1.9]; some fold/seed pairs give identical scores). Whatever small CV advantage
  exists is not attributable to the spatial cluster map.

## Mechanism check (pre-registered criterion b): fails

From `audit/P2.2_v2/fcm_behaviour.json`, on each fold's held-out images, final weights:

| quantity | threshold | v1 E2_full | **v2 V2_full (15 models)** |
|---|---|---|---|
| mean within-image gate SD | ≥ 0.02 | 0.005 | **0.0009** (range 0.0007–0.0010) |
| gate mean | n/a | 0.50 | 0.501 |
| predictions changed when U is replaced by its mean | ≥ 1 % | 0 % | **0 % in 15/15** |
| macro-F1 change when U is replaced by its mean | n/a | 0 | 0.0 in 15/15 |
| largest off-diagonal center cosine | n/a | ≈ 1 (2 of 3 centers identical) | ≈ 1 in 15/15 |

Why:
- **The projection learns almost nothing.** Starting from zero, `fcm_fusion.proj` ends with
  max |w| 0.020–0.027 and max |b| 0.015–0.021 (v1 kept its Kaiming init, std 0.046). The gate
  argument W·U + b therefore stays within about ±0.05, so σ(·) ≈ 0.50 ± 0.01. The gate is again
  a near-constant ×1.5 scaling of the stage features.
- **The centers still collapse.** In every V2_full model the 3 centers lie on one axis: pairwise
  cosines are +1 and −1 (≥ 0.999 in magnitude). The membership maps do vary in space (spatial
  SD of U ≈ 0.27), but they carry at most one direction of information, and the gate ignores them.
- **The init bug was real but not the only cause.** Fixing it removed the random Kaiming
  projection. It did not make the network use U. Centers collapse independently of the
  projection init (same collapse as v1, `audit/P2.2/REPORT.md`).

Figure: `paper_assets/fig_fcm_gate_diagnostics.png` (v1 and v2 side by side, dashed lines =
pre-registered thresholds). Per-model membership maps: `audit/P2.2_v2/figures/`.

## External (BUS-UCLM, descriptive)

15 models per arm; CI resamples the 38 patients, then models.

| arm | macro-F1 | malignant sens. | accuracy | balanced acc. | macro AUC |
|---|---|---|---|---|---|
| V2_full | 39.4 ± 10.7 [32.4, 46.1] | 17.8 ± 12.6 [9.0, 28.4] | 46.9 ± 11.7 [38.6, 54.6] | 47.5 ± 6.9 [42.8, 52.6] | 76.5 ± 3.1 [71.5, 81.4] |
| V2_const | 41.2 ± 10.4 [33.7, 48.1] | 19.3 ± 13.5 [10.4, 30.2] | 48.9 ± 11.4 [40.4, 56.7] | 48.8 ± 6.8 [43.8, 54.3] | 76.7 ± 3.7 [71.5, 81.8] |
| V2_nofcm | 44.8 ± 8.4 [38.3, 50.8] | 46.7 ± 19.5 [32.2, 62.3] | 48.5 ± 11.5 [41.3, 55.6] | 52.5 ± 5.0 [47.0, 58.0] | 76.3 ± 3.3 [71.0, 81.4] |

V2_full − V2_nofcm: macro-F1 −5.4 [−11.5, +1.0]; **malignant sensitivity −29.0 [−40.9, −18.1]**;
macro AUC +0.3 [−1.9, +2.8].

Pooled confusion (15 models × 683 images; rows = true class, share predicted benign / malignant / normal):

| true | V2_full | V2_const | V2_nofcm |
|---|---|---|---|
| benign | 89 / 6 / 5 % | 88 / 6 / 6 % | 71 / 22 / 6 % |
| malignant | **76 / 18 / 7 %** | 74 / 19 / 7 % | 44 / 47 / 10 % |
| normal | 59 / 6 / 36 % | 55 / 6 / 39 % | 39 / 22 / 39 % |

**Reading:**
- Both arms with the gate (V2_full and V2_const) call most external malignant lesions benign.
  The no-FCM arm does this far less often.
- Ranking ability is the same (AUC 76.5 vs 76.3). The difference is where the decision threshold
  falls under domain shift, not what the network can separate.
- v1 showed the same direction (E2_full 21.1 vs E2_nofcm 36.7 malignant sensitivity).
- Because V2_const behaves like V2_full, this is an effect of the constant ×1.5 gate scaling, not
  of clustering.
- On the in-domain CV, the same arms have slightly higher malignant sensitivity. The in-domain
  gain therefore does not transfer.

## Caveats

- v2 CV numbers (about 80 % macro-F1) are **not comparable** with v1 test numbers (74.5): different
  evaluation sets (CV held-out folds vs the 113-image test set), different selection (none vs
  validation-selected), different training length. Also not comparable with v1 E5 CV, which
  selected on the scored fold.
- Deterministic kernels make a run bit-reproducible on the same GPU type. The 45 runs ran on 5
  GPU types, so runs are not bitwise comparable across nodes. Paired differences are still paired
  by (fold, seed).
- No test-set tuning: the v3 test split was not used, and no decision depended on it.

## What this changes for the paper (input to P4.4)

- The statement "the FCM idea is untested, not refuted" is now stronger and more precise. With the
  init bug fixed, the trained gate still ignores the cluster maps (0/15 models pass), because the
  learned centers collapse. The branch as designed does not learn clustering-guided attention under
  this recipe.
- Any small benefit of the branch on in-domain CV is a constant feature rescaling. V2_const
  reproduces it, and it is not significant on the primary metric. On external data it coincides with
  a large loss of malignant sensitivity.
- Ideas that might make U matter (center repulsion / diversity loss, higher gate LR, no weight
  decay on the gate, a membership-map auxiliary loss) would be a **new** pre-registered protocol
  (v3). They must not be tuned on these results.

## Files and checksums

```
217235908717df647bb0547eda9412e2dc1fd8d0b750258c137a3e1ac72d46a0  results/protocol_v2/cv/results.json
0853d5f8ffd7bfe83b17b96e60abc22c98174bbc3cfad604ae48ae6caefd3077  results/protocol_v2/external/results.json
69628759da774ea7d46ea10b24974aa6fb8e7ac4baff0934e84ec4c8bf09c453  audit/P2.2_v2/fcm_behaviour.json
```

Paper assets: `table8_v2_cv`, `table9_v2_external`, `fig_v2_forest.png`, `fig_fcm_gate_diagnostics.png`.
Slurm: `slurm_scripts/protocol_v2.slurm`, `slurm_scripts/fcm_probe_v2.slurm`.
