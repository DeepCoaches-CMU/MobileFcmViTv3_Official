# Protocol v3: multi-site training, mask-guided FCM, calibrated operating points

**Status:** pre-registration. Locked by `protocol/v3/LOCK.sha256` before any full-length run.
Smoke tests (2 epochs, 64 images per split, plus a 1-epoch timing run) are allowed before the lock
and are not analysed.

**Strategies tested** (numbering from the 2026-12-04 discussion):
- 1: train on several hospitals, evaluate on one left out;
- 3: mask-guided clustering;
- 5: site-calibrated operating points and abstention.

Strategies 2 (shortcut audit) and 4 (distillation) come later, as separate protocols.

## 1. Why

- v1/v2: the FCM branch never used its cluster maps. The centers collapse, and the gate is a
  constant ×1.5.
- All BUSI-only models fail on BUS-UCLM. The ranking ability (AUC about 77) survives, but the
  operating point does not (malignant sensitivity 18–47 %).
- v3 asks three questions:
  - Does training on several sites fix external performance?
  - Does supervising one cluster with the lesion mask make the clustering branch work, and help?
  - Can a small labelled calibration set from a new site restore the intended operating point?

## 2. Data (`scripts/build_v3_manifest.py` → `data/v3_manifest.csv`, `data/v3_splits.json`)

| site | origin | images (benign / malignant / normal) | patients | masks | licence |
|---|---|---|---|---|---|
| BUSI | Egypt, LOGIQ E9 | 427 / 203 / 131 (cross-label groups excluded) | 581 proxy groups | yes | as v1 |
| BUS_UCLM | Spain, ACUSON S2000 | 174 / 90 / 419 | 38 | yes | Mendeley, as v1 |
| BUS_BRA | Brazil, GE Logiq 5/7, Toshiba, U-Systems | 1268 / 607 / 0 | 1064 | yes | CC BY 4.0 (Zenodo 10.5281/zenodo.8231412) |
| BrEaST | Poland | 154 / 98 / 4 | 256 | yes | CC BY 4.0 (TCIA BrEaST-Lesions_USG) |

- No byte-identical image is shared between sites (asserted by the builder).
- Patient IDs:
  - real for BUS_UCLM, BUS_BRA and BrEaST;
  - proxy groups for BUSI (P1.1).
- **Leave-one-site-out (LOSO):** for each held-out site S, all splits are made by patient with
  seed 20261204, stratified by each patient's worst label.
  - `source_train`: the other 3 sites, 85 % of each site's patients.
  - `source_val`: the other 3 sites, the remaining 15 %. It is never used for selection, only for
    calibration (§4).
  - `target_calib`: 20 % of S's patients. Used only to set a site-specific threshold (§4).
  - `target_eval`: the other 80 % of S's patients. **All reported held-out metrics come from it.**
- **Prior exposure, declared:**
  - BUS_UCLM was the external set in v1/v2, and its results motivated strategy 5.
  - The BUSI v3 test images were opened once in v1.
  - In v3 these images are used for training (3 folds) and as a held-out site (1 fold).
  - No v3 decision is made on any held-out site's results.

## 3. Arms (`protocol/v3/arms_v3.yaml`); 4 arms × 4 held-out sites × 3 seeds (11, 22, 33) = 48 runs

| arm | FCM | center-diversity loss | lesion-mask loss |
|---|---|---|---|
| V3_nofcm | no | n/a | no |
| V3_seg | no | n/a | yes, through a 1×1 conv head on the final features (control) |
| V3_fcm | yes, init fixed (v2) | λ_div = 0.1 | no |
| **V3_mgfcm** | yes, init fixed | λ_div = 0.1 | **yes: BCE(U₀, lesion fraction per 7×7 cell), λ_mask = 0.5** |

- **Center-diversity loss:** mean squared off-diagonal cosine between the L2-normalised centers.
  It targets the collapse seen in v1/v2, where the centers sat on one axis (cos ±1).
- **Lesion target:** the lesion mask (union of the site's lesion masks; empty for normal images)
  average-pooled to the feature grid. Mixup/CutMix and the crop and flip augmentations are
  applied identically to the masks.
- The loss weights λ_div = 0.1 and λ_mask = 0.5 are fixed a priori, not tuned. They were chosen
  so that each term starts at a magnitude below the task loss (about 1).
- **Recipe (`protocol/v3/base_v3.yaml`):** the v1/v2 recipe, except **60 fixed epochs** and final
  raw weights (no EMA, no checkpoint selection), deterministic kernels.
  - 60 epochs is an a-priori compute choice: about 2.8× v2's sample count for about 4.6× the
    data. It was not tuned.
- Class weights: inverse frequency of `source_train`.
- Trainer: `protocol/v3/train_v3.py`. Slurm: `slurm_scripts/protocol_v3.slurm`, array over
  `protocol/v3/tasks_v3.txt`.

## 4. Strategy 5: calibration and operating points (post hoc, no retraining)

- **Malignancy score:** s = P(malignant) after temperature scaling. T is fitted on `source_val`
  by NLL (grid 0.25–8).
- **Operating point:** the largest threshold giving ≥ 90 % malignant sensitivity. It is chosen on
  - `source_val` (**source threshold**: needs no target labels), or
  - `target_calib` (**site threshold**: needs a small labelled set from the new site).
- **Abstention:** at the site threshold, the 20 % of target cases whose logit(s) is closest to the
  threshold logit are referred. Sensitivity and specificity are reported on the remaining 80 %.

## 5. Analysis (`scripts/protocol_v3_results.py` → `results/protocol_v3/`)

**Unit of analysis:**
- Metrics are computed per run on its held-out site's `target_eval`.
- Site value = mean over seeds. Arm value = mean over the 4 sites (equal weight).
- 95 % CIs: two-level bootstrap with 2000 replicates (seed 20261204). Each replicate resamples
  seeds, then patients within each site. Comparisons use the same resample for both arms.

**Primary endpoint:** malignant-vs-rest **ROC AUC**, comparison V3_mgfcm − V3_nofcm.

**Claim "mask-guided FCM improves performance"** requires all of:
- (a) the Δ AUC CI excludes 0 in favour of V3_mgfcm;
- (b) the mechanism check passes in the majority (≥ 7/12) of V3_mgfcm runs:
  - gate within-image SD ≥ 0.02, and
  - ≥ 1 % of target predictions change when U is replaced by its dataset mean
  (same definitions as v2, measured on `target_eval`).

**Claim "the clustering route adds to plain mask supervision"** additionally requires the
V3_mgfcm − V3_seg Δ AUC CI to exclude 0 in favour of V3_mgfcm.

**Secondary (reported whatever the outcome; not used for any decision):**
- at both thresholds: sensitivity, specificity, PPV, malignant F1, balanced accuracy;
- ECE before and after scaling;
- abstention sensitivity and specificity;
- 3-class accuracy and macro-F1 (over the classes present at the site);
- per-site values;
- U₀–lesion pixel AUC and soft Dice;
- center cosines;
- comparisons V3_mgfcm − V3_seg, V3_mgfcm − V3_fcm, V3_seg − V3_nofcm, V3_fcm − V3_nofcm.

**Strategy 1 (descriptive):** the 15 BUSI-only v2 V2_nofcm models are scored on the same
`target_eval` patients of BUS_UCLM, BUS_BRA and BrEaST. They are compared with V3_nofcm on those
three sites.
- This comparison bundles more data with more sites and a different schedule. It is reported as
  "single-site vs multi-site training", not as a controlled effect of site diversity.

**Strategy 5 (descriptive):** for each arm and site:
- |achieved sensitivity − 90 %| under the source threshold vs the site threshold;
- specificity at each;
- ECE before and after temperature scaling.

**Reporting:**
- Every run, site and seed is reported, whatever the outcome.
- A negative result is reported as "no detectable benefit under this protocol".
- No arm, weight, epoch count or threshold rule is changed after the lock. A deviation is
  recorded in §7 with its reason, and analyses that depend on it are flagged.

## 6. Compute

- 48 runs on the preemptible GPU partition, with requeue and resume from `last.pth.tar` every
  epoch.
- Smoke timing: one epoch on the largest training fold takes about 9 s, so about 10–15 min per run
  including scoring.

## 7. Deviations

Pre-lock changes from the smoke test (allowed; no full-length run existed):
- `seg_head` (V3_seg) was Kaiming-initialised by `_init_weights`, giving an initial mask BCE of
  about 8 (× λ 0.5 = 4, which dominates the task loss). It is now zero-initialised (initial BCE
  ln 2 ≈ 0.69), matching the zero-init FCM gate and V3_mgfcm's initial mask BCE of about 0.5.

Post-lock deviations: (none yet)
