# Protocol v4: context suppression (H1) × distillation (H2), tested on fresh external sites

**Status:** DONE 2026-12-13.
- Pre-registration: `protocol/v4/Protocol_v4.md`, locked by `protocol/v4/LOCK.sha256` on
  2026-12-04 at 17:15, before any full-length run. The analysis follows its §4–§5 unchanged.
- **Deviations after the lock: three, all operational** (`protocol/v4/DEVIATIONS.md`):
  - D1: home disk full and a faulty node; everything was re-run from scratch.
  - D2: `/data` nearly full; one teacher resumed from its checkpoint.
  - D3: `/data` full again; unfinished runs resumed or restarted.

  None changed code, configs, task files, data or the analysis. The LOCK was verified before every
  resubmission and before the analysis.

**Verdicts, by the pre-registered rules** (fresh sites BUDIAT + TUHD, malignant AUC, 97.5 % CIs):

| question | verdict |
|---|---|
| **H1:** does classifying only the model's own lesion region help on unseen hospitals? (P1: S_ctx\|ctx − S_base\|full) | **No. It is significantly worse:** Δ AUC **−8.6 [−13.3, −3.9]** |
| **H2:** does distilling a ConvNeXt-Base teacher into the mobile student help? (P2: S_kd\|full − S_base\|full) | **No detectable benefit:** Δ AUC **−1.2 [−4.0, +0.9]** |

Following §5 wording: **"no detectable benefit on fresh external sites"** for both hypotheses. For
H1 the data also exclude any benefit: the whole CI lies below zero.

## Runs

| | |
|---|---|
| Training data | the 4 v3 sites (BUSI, BUS_UCLM, BUS_BRA, BrEaST); manifest `data/v4_manifest.csv` |
| Fresh test sites | BUDIAT (162 images, 54 malignant) and TUHD (472 images, 277 malignant), from BUS-CoT. Never used for any earlier decision. Split by patient: 20 % `target_calib` (site threshold only), 80 % `target_eval` (all reported metrics) |
| Design | 5 folds (ALL + 4 LOSO) × 3 seeds (11, 22, 33); 15 teachers + 60 students = 75 runs; 60 fixed epochs, final raw weights, no selection |
| Final jobs | teachers 11502214, students 11502215: all COMPLETED, 75/75 DONE. Earlier attempts: 11392412/13, 11392583/84, 11392776/77 (see deviations) |
| Resumptions | 39 run directories contain a `run_info_restart*.json`, from resuming after the disk failures. Resumption is not bit-identical to an uninterrupted run |
| Numbers | `scripts/protocol_v4_results.py` → `results/protocol_v4/SUMMARY.md`, `results.json` |

## Primary: fresh external sites (mean of BUDIAT and TUHD)

Value = mean over sites of the mean over seeds. Two-level bootstrap CIs (2000 replicates, seed
20261206: seeds, then patients within each site). Thresholds target ≥ 90 % malignant sensitivity.
`ctx` = context outside the model's own lesion map suppressed; `full` = whole image.

| unit | malig. AUC | sens @site | spec @site | PPV @site | F1 @site | ECE (cal.) |
|---|---|---|---|---|---|---|
| S_base\|full | **82.9** [78.0, 87.5] | 91.1 [86.3, 94.9] | 42.3 [36.3, 48.7] | 56.6 [50.8, 62.6] | 68.3 [62.5, 73.5] | 14.4 [13.0, 19.5] |
| S_ctx\|ctx | **74.3** [69.3, 79.3] | 93.4 [87.5, 97.4] | 25.6 [21.1, 30.2] | 51.5 [46.0, 57.1] | 64.9 [58.8, 70.2] | 20.5 [18.7, 26.2] |
| S_kd\|full | **81.7** [76.9, 86.4] | 92.0 [88.1, 95.1] | 36.5 [29.7, 43.8] | 54.8 [49.0, 60.8] | 67.0 [61.2, 72.2] | 13.7 [12.9, 19.2] |
| S_kd_ctx\|ctx | 76.1 [70.7, 80.9] | 89.9 [84.4, 94.3] | 36.6 [30.1, 43.0] | 54.2 [48.0, 60.1] | 66.9 [61.3, 71.7] | 20.2 [18.5, 26.1] |
| S_ctx\|full | 82.4 [77.6, 87.1] | 89.5 [85.0, 93.4] | 40.2 [32.0, 48.5] | 55.6 [49.3, 61.9] | 67.0 [60.9, 72.4] | 14.9 [13.5, 20.5] |
| S_base\|ctx | 75.8 [70.4, 80.7] | 83.9 [76.5, 91.4] | 51.8 [40.1, 62.2] | 60.5 [53.0, 68.4] | 70.0 [64.0, 75.5] | 24.8 [20.2, 30.5] |
| T_convnext\|full | 84.8 [80.1, 89.0] | 89.3 [84.5, 93.6] | 42.6 [30.0, 56.7] | 56.9 [49.9, 64.4] | 67.3 [61.1, 73.0] | 12.3 [10.8, 17.7] |

| comparison | role | CI | Δ AUC | Δ sens @site | Δ spec @site |
|---|---|---|---|---|---|
| **S_ctx\|ctx − S_base\|full** | **P1, co-primary** | 97.5 % | **−8.6 [−13.3, −3.9]** | +2.3 [−3.3, +7.2] | −16.6 [−24.2, −9.4] |
| **S_kd\|full − S_base\|full** | **P2, co-primary** | 97.5 % | **−1.2 [−4.0, +0.9]** | +0.9 [−2.7, +4.6] | −5.8 [−12.1, +0.0] |
| S_kd_ctx\|ctx − S_base\|full | secondary | 95 % | −6.9 [−11.2, −2.3] | −1.2 [−5.1, +2.8] | −5.7 [−13.7, +1.4] |
| S_base\|ctx − S_base\|full | inference-only suppression | 95 % | −7.2 [−10.9, −3.7] | −7.2 [−15.9, +1.5] | +9.5 [−2.9, +20.9] |
| S_ctx\|full − S_base\|full | ctx-trained, full-image inference | 95 % | −0.6 [−3.5, +2.6] | −1.6 [−5.9, +2.5] | −2.1 [−10.3, +5.4] |
| S_kd_ctx\|ctx − S_ctx\|ctx | KD given ctx | 95 % | +1.8 [−2.2, +6.1] | −3.5 [−7.8, +0.5] | +10.9 [+3.8, +18.4] |
| T_convnext − S_base | teacher vs student | 95 % | +1.9 [−1.7, +5.4] | −1.9 [−7.0, +3.2] | +0.3 [−10.7, +12.9] |
| S_kd − T_convnext | distilled student vs teacher | 95 % | −3.1 [−6.5, +0.3] | +2.8 [−2.0, +7.8] | −6.1 [−20.8, +5.8] |

Per site (malignant AUC, mean ± SD over seeds):

| unit | BUDIAT | TUHD |
|---|---|---|
| S_base\|full | 85.9 ± 1.2 | 80.0 ± 1.8 |
| S_ctx\|ctx | 78.8 ± 2.0 | 69.8 ± 1.3 |
| S_kd\|full | 85.1 ± 1.0 | 78.4 ± 0.1 |
| T_convnext\|full | 87.2 ± 1.5 | 82.5 ± 0.9 |

The direction is the same at both sites: suppression lowers AUC at BUDIAT and TUHD, and
distillation does not raise it at either.

**Lesion map found no lesion** (ctx mode keeps the whole image): 20–35 % of fresh `target_eval`
images, depending on arm and site (S_ctx: BUDIAT 32.3 %, TUHD 20.1 %).

## Secondary: leave-one-site-out replication (sites re-used from v3/S2; no decision)

| comparison | Δ AUC (95 % CI) |
|---|---|
| S_ctx\|ctx − S_base\|full | −5.8 [−10.0, −1.5] |
| S_kd\|full − S_base\|full | −0.9 [−1.9, +0.2] |
| S_base\|ctx − S_base\|full | −3.5 [−5.7, −1.3] |
| S_ctx\|full − S_base\|full | +2.1 [−0.3, +4.5] |
| T_convnext − S_base | **+6.7 [+4.2, +9.5]** |
| S_kd − T_convnext | −7.6 [−10.4, −5.2] |

The LOSO folds agree with the fresh sites on both co-primary questions.

## Interpretation (post hoc; not part of the pre-registered decision)

1. **Context suppression at inference is what hurts.** Suppressing context at test time lowers
   AUC whether or not the model was trained with it (S_base\|ctx −7.2, S_ctx\|ctx −8.6). Training
   with suppression but testing on full images changes nothing (−0.6). Two plausible causes, not
   separated by this design:
   - the predicted lesion maps are imperfect: no lesion was found in 20–35 % of images, and the
     11-px dilation may still cut off margins;
   - tissue around the lesion carries real diagnostic signal (posterior shadowing or enhancement,
     margins, surrounding architecture), not just site artefacts.
2. **The S2 hypothesis did not replicate.** S2's observation (mask-supervised models do better on
   lesion-only images of unseen sites) came from re-used sites. On fresh data, own-map context
   suppression is clearly harmful. The S2 finding that models *use* site-specific context still
   stands; removing that context this way does not fix generalization.
3. **Distillation had little to transfer.** On the fresh sites the 88 M-parameter teacher is
   only +1.9 [−1.7, +5.4] AUC above the student, a difference not distinguishable from zero. On
   LOSO the teacher is clearly better (+6.7), yet the distilled student still does not gain
   (−0.9). So the KD recipe as specified (α 0.5, T 2) fails to transfer even a real gap.
4. **Fresh-site performance is better than expected.** S_base reaches AUC 82.9 on the fresh
   sites, compared with 72–76 on v3 held-out sites and 78.5 on the v4 LOSO folds. At ≈ 90 %
   sensitivity, specificity is still only about 42 %, and calibration error (≈ 14 % ECE) is not
   reduced by source-fitted temperature scaling.

## Consequences

- Neither mitigation is recommended. S_base (full image) remains the reference student.
- For write-up: this is a clean, pre-registered negative result on fresh external data. Strategy 2
  (models use site context) plus v4 (removing context with the model's own lesion map makes
  things worse) belong together as one finding.
- Open before publication:
  - BUS-CoT licence terms (the figshare licence field is empty) must be confirmed with its
    authors;
  - the origin of the TUHD site should be checked against the BUS-CoT paper.

## Files and checksums (sha256)

| file | sha256 |
|---|---|
| `results/protocol_v4/SUMMARY.md` | `3e38a56ff1129f2028e9811b491580a849d3f91eb13adbd2f785e79dc0632c7b` |
| `results/protocol_v4/results.json` | `ea2e0d5dc079214ef6809db9611fb3a2233066c8019fb3677ee8f797352f7d5f` |
| `data/v4_manifest.csv` | `51b138de03d103c3dd037c95a81313fa9afb0bee917614fb5e4ba4c8f212f16b` |
| `data/v4_splits.json` | `fb19b5a672b4f42d849f13ed567d2437c9f8695bdfaf72da34c0210a041d3a90` |

Run outputs: `runs_v4/` in the repository holds every run's predictions, logs, `final.json` and
`run_info*.json` (75 runs, no checkpoints). Re-running the analysis from it reproduces
`results/protocol_v4/` byte-for-byte. Full outputs including checkpoints:
`/data/user_data/jgibson2/ultrascannet_data/runs_v4` (CMU Babel cluster).
