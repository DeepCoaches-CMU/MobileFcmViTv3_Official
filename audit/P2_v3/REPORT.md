# Protocol v3: multi-site LOSO, mask-guided FCM, calibrated operating points

**Status:** DONE 2026-12-04 (uncommitted).
- Pre-registration: `protocol/v3/Protocol_v3.md`, locked by `protocol/v3/LOCK.sha256` at
  2026-12-04T14:08 before any full-length run. The analysis follows its §5 unchanged.
- **Deviations after the lock: none.** One pre-lock change (seg-head init) is recorded in §7 of
  the protocol.

**Verdicts, by the pre-registered rules:**

| question | verdict |
|---|---|
| Strategy 3: does mask-guided FCM improve performance? (needs a + b) | **No.** (a) Δ AUC −0.2 [−2.3, +1.9]; (b) mechanism check passes in 0/12 runs |
| Does the clustering route add to plain mask supervision? | **No.** V3_mgfcm − V3_seg Δ AUC −0.2 [−2.4, +2.5] |
| Strategy 1: multi-site vs BUSI-only training (descriptive) | AUC +1.3 on the 3 external sites; thresholds transfer much better (malignant sensitivity at the source threshold 75.9 vs 60.6 %), at lower specificity |
| Strategy 5: site-calibrated threshold (descriptive) | Restores about 90 % malignant sensitivity on new sites, but specificity is then only 25–50 % |

## Runs

| | |
|---|---|
| Data | 4 sites, 3,575 images (`data/v3_manifest.csv`, sha256 `44ea7695…`): BUSI 761, BUS_UCLM 683, BUS_BRA 1,875 (new, CC BY 4.0), BrEaST 256 (new, CC BY 4.0). All lesion images have masks |
| Design | leave-one-site-out: 4 arms × 4 held-out sites × 3 seeds = 48 runs. 60 fixed epochs, final raw weights, no selection |
| Held-out metrics | the held-out site's `target_eval` (80 % of its patients). `target_calib` (20 %) is used only for the site threshold |
| Jobs | Slurm array 11390124, 48/48 COMPLETED, 4.4 GPU-hours (mean 5.5 min/run). GPUs: L40S, L40, A6000, A100 40GB, RTX PRO 6000 |
| Preemptions | 3 runs resumed from `last.pth.tar` (V3_fcm_BUSI_seed22, V3_mgfcm_BrEaST_seed22, V3_nofcm_BUS_BRA_seed11). Resumption is not bit-identical to an uninterrupted run |
| Reference | the 15 BUSI-only v2 V2_nofcm models, scored on the same target patients (job 11390125, `runs_v3_ref/`) |
| Numbers | `scripts/protocol_v3_results.py` → `results/protocol_v3/` and `results/protocol_v3_ref/` |

## Primary: V3_mgfcm − V3_nofcm, malignancy AUC, mean over the 4 held-out sites

Arm values are the mean over sites of the mean over seeds, with two-level bootstrap 95 % CIs
(2000 replicates: seeds, then patients within each site).

| arm | malig. AUC | sens @site thr | spec @site thr | PPV @site thr | F1 (malig.) @site thr | sens @source thr | spec @source thr | 3-class macro-F1 | 3-class acc. |
|---|---|---|---|---|---|---|---|---|---|
| V3_nofcm | 78.6 [75.1, 81.8] | 88.5 [83.5, 92.4] | 35.7 [32.0, 39.6] | 34.3 [31.0, 38.1] | 48.7 [44.6, 52.7] | 78.9 [72.3, 84.8] | 61.0 [57.9, 63.8] | 51.7 [49.1, 55.9] | 60.1 [57.2, 63.0] |
| V3_seg | 78.6 [75.0, 82.0] | 88.9 [85.0, 92.7] | 36.9 [29.0, 43.5] | 35.3 [31.9, 39.2] | 49.6 [45.6, 53.7] | 72.7 [67.0, 78.4] | 71.4 [66.2, 77.7] | 51.8 [48.8, 56.2] | 60.0 [56.5, 64.0] |
| V3_fcm | 77.3 [73.6, 80.6] | 89.4 [85.5, 92.6] | 32.1 [27.1, 37.0] | 33.4 [30.2, 37.3] | 47.7 [43.8, 51.9] | 74.7 [66.2, 83.1] | 65.3 [59.0, 70.9] | 52.0 [48.4, 56.7] | 61.2 [57.0, 65.3] |
| V3_mgfcm | 78.4 [75.1, 81.7] | 90.2 [87.1, 92.9] | 33.5 [29.3, 38.2] | 34.5 [31.4, 38.3] | 48.8 [44.9, 52.9] | 77.6 [73.0, 82.4] | 63.4 [60.4, 66.4] | 51.1 [47.8, 55.4] | 59.3 [55.9, 62.7] |

| comparison | Δ AUC | Δ sens @site | Δ spec @site | Δ PPV @site | Δ F1 @site |
|---|---|---|---|---|---|
| **V3_mgfcm − V3_nofcm (primary)** | **−0.2 [−2.3, +1.9]** | +1.7 [−1.2, +5.0] | −2.2 [−4.6, +0.4] | +0.3 [−1.0, +1.9] | +0.1 [−1.4, +2.0] |
| V3_mgfcm − V3_seg | −0.2 [−2.4, +2.5] | +1.3 [−2.2, +4.4] | −3.4 [−9.0, +3.5] | −0.7 [−2.6, +1.4] | −0.8 [−2.5, +1.2] |
| V3_mgfcm − V3_fcm | +1.1 [−0.8, +3.2] | +0.7 [−1.5, +3.0] | +1.3 [−1.0, +3.9] | +1.1 [+0.2, +1.9] * | +1.1 [+0.2, +2.1] * |
| V3_seg − V3_nofcm | −0.0 [−2.2, +2.3] | +0.4 [−4.0, +6.3] | +1.2 [−6.4, +6.8] | +1.0 [−0.6, +2.6] | +0.9 [−0.7, +2.7] |
| V3_fcm − V3_nofcm | −1.3 [−2.8, +0.1] | +1.0 [−1.3, +3.5] | −3.5 [−6.3, −0.6] * | −0.9 [−2.1, +0.6] | −0.9 [−2.4, +0.8] |

`*` = CI excludes 0. These are secondary comparisons, with no multiplicity correction; none affects a verdict.

Per-site AUC, mean ± SD over seeds (all metrics per site: `results/protocol_v3/SUMMARY.md`):

| arm | BUSI | BUS_UCLM | BUS_BRA | BrEaST |
|---|---|---|---|---|
| V3_nofcm | 90.3 ± 0.1 | 72.6 ± 0.8 | 75.1 ± 2.0 | 76.4 ± 3.1 |
| V3_seg | 89.3 ± 0.7 | 74.4 ± 3.6 | 76.5 ± 1.4 | 74.1 ± 2.5 |
| V3_fcm | 89.0 ± 0.9 | 71.3 ± 4.5 | 74.1 ± 1.1 | 74.9 ± 1.6 |
| V3_mgfcm | 89.1 ± 0.7 | 75.1 ± 2.8 | 74.4 ± 1.5 | 75.1 ± 1.6 |

## Mechanism (`final.json` → `mechanism_target_eval`, on target_eval)

| arm | runs passing (gate SD ≥ 0.02 and ≥ 1 % preds change) | gate SD within image | % preds changed (U → mean) | U₀ lesion pixel AUC | U₀ soft Dice | max \|center cosine\| |
|---|---|---|---|---|---|---|
| V3_fcm | 0/12 | 0.0009 (0.0005–0.0011) | 0.04 (0–0.49) | 0.57 (0.17–0.85) | 0.18 | 0.10 (0.08–0.13) |
| V3_mgfcm | 0/12 | 0.0007 (0.0004–0.0009) | 0.10 (0–0.36) | **0.92 (0.92–0.93)** | 0.36 | 0.31 (0.29–0.33) |

**Reading:**
- **The two ingredients worked as designed:**
  - the diversity loss prevents center collapse (max |cos| 0.10–0.31; v1/v2 ≈ 1.0);
  - mask guidance makes U₀ a good lesion map on unseen sites (pixel AUC 0.92).
- **The gate still ignores the map.** In every FCM model:
  - the gate's spatial SD stays below 0.001;
  - replacing U by its mean changes ≤ 0.5 % of predictions.
- The bottleneck is not cluster quality but the fusion: a zero-initialised 1×1 projection from 3
  maps into a sigmoid gate, trained jointly with a strong pretrained backbone, never grows large
  enough to modulate features.
- The classifier reaches the same AUC without the map.
- This is a specific, reportable reason why this design of clustering-guided attention fails.

## Strategy 1: multi-site vs single-site training (descriptive; on the 3 sites the BUSI-only models never saw)

| | AUC | sens @source thr | spec @source thr | spec @site thr | 3-class acc. | ECE (raw) |
|---|---|---|---|---|---|---|
| BUSI-only v2 (15 models) | 73.4 | 60.6 | 65.0 | 30.8 | 51.8 | 12.2 |
| V3_nofcm, multi-site (3 seeds per site) | 74.7 | 75.9 | 55.9 | 38.3 | 56.8 | 11.3 |

Per site, AUC BUSI-only → multi-site: BUS_UCLM 73.9 → 72.6; BUS_BRA 73.9 → 75.1; BrEaST 72.5 → 76.4.
3-class accuracy: BUS_UCLM 50.5 → 45.9; BUS_BRA 60.3 → 69.7; BrEaST 44.5 → 54.9.

**Reading:**
- Training on more sites barely improves ranking (+1.3 AUC). It mainly makes the operating point
  more portable: a threshold chosen on the source sites for 90 % sensitivity gives 76 % on a new
  site, vs 61 % for BUSI-only models.
- The comparison bundles more data, more sites and a different schedule (unpaired, as
  pre-registered). It is not a controlled effect of site diversity.
- BUSI-only CIs: `results/protocol_v3_ref/SUMMARY.md`.

## Strategy 5: site-calibrated operating point (descriptive)

- A 20 % labelled calibration set from the new site brings malignant sensitivity back to about
  90 % on the remaining patients (V3_nofcm 88.5 [83.5, 92.4]).
  - Exception: BUS_UCLM, where the calibration set holds only about 8 patients (19 malignant
    images). Sensitivity there is 78 ± 8 % for V3_nofcm.
- **The price is low specificity:** 36 % on average at 90 % sensitivity (BUSI held-out 28 %,
  BUS_UCLM 50 %, BUS_BRA 36 %, BrEaST 29 %; PPV 34 %).
  - This is the direct consequence of AUC about 75 on new sites. No threshold rule can fix it.
    Only better ranking can.
- **Temperature scaling barely changes calibration:** ECE 9.5 → 9.4 %. T is fitted on the source
  sites and does not transfer.
- **Abstention** (refer the 20 % of cases nearest the threshold) raises sensitivity a little
  (e.g. BUS_BRA 89 → 93 %) but lowers specificity on the retained cases. At this operating point
  it is not useful.

## Consequences

1. **The clinical gap is ranking ability on unseen sites** (AUC 72–76 vs about 90 in-domain), not
   the classifier head or the threshold. Strategies 2 (shortcut audit) and 4 (distillation from a
   stronger teacher) target exactly this, and are the next steps as planned.
2. **The FCM branch, as designed, does not work** even with collapse fixed and lesion-aligned
   clusters. Making U matter would need a different fusion: for example,
   - U used as a spatial pooling weight for the classifier;
   - a gate with its own learning rate or no weight decay.

   That would be a new protocol, and is not recommended over strategies 2 and 4.
3. For the paper: the multi-site LOSO result is a stronger, more honest external evaluation than
   BUS-UCLM alone. Its headline is "AUC 73–76 on unseen hospitals; 90 % sensitivity costs
   specificity of about 30–50 %".

## Files and checksums

```
results/protocol_v3/results.json, SUMMARY.md       (V3 arms, 4 sites)
results/protocol_v3_ref/results.json, SUMMARY.md   (BUSI-only reference, 3 sites)
runs_v3/<arm>_<site>_seed<NN>/{predictions/*.csv, final.json, train_log.jsonl, run_info*.json}
data/v3_manifest.csv  44ea76958c71ed266e2299140400d256d319114c9a71b5ab68c69cb2adae65a5
data/v3_splits.json   cf38f638dbcafe8c2dffa92eab04830a3edd3154e88fec73f41a0bc3237cc64c
```
Model weights (`runs_v3/*/last.pth.tar`) are git-ignored.
a236879a16136a5c698f5c741b907ad513ed77ce11dce8c78a0cfbf5c48dff81  results/protocol_v3/results.json
4264b9504ff217a74b17ef55a8fed3288de433a6b32289f297587b1c62a953b3  results/protocol_v3_ref/results.json
