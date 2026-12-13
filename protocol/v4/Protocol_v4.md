# Protocol v4: context suppression (strategy 2 mitigation) × distillation (strategy 4)

**Status:** pre-registration. Locked by `protocol/v4/LOCK.sha256` before any full-length run.
- Smoke tests (2 epochs, 64 images; one full-size epoch for timing) are allowed before the lock
  and are not analysed.

## 1. Why

- **v3:** on unseen hospitals the models rank at AUC 72–76. At 90 % malignant sensitivity, that
  leaves specificity at 25–50 %.
- **Strategy 2 audit:** the models use site-specific information outside the lesion, which does
  not transfer.
- **Two hypotheses to test:**
  - **H1 (context suppression):** classifying only the lesion region found by the model's own
    lesion map improves performance on unseen hospitals.
    - The idea came from held-out-site data in the S2 audit (mask-supervised models did better on
      lesion-only images of unseen sites). It therefore **must be confirmed on data never used
      before**: the fresh sites below.
  - **H2 (distillation):** distilling a large pretrained teacher into the mobile student improves
    ranking on unseen hospitals.

## 2. Data (`scripts/build_v4_manifest.py` → `data/v4_manifest.csv`, `data/v4_splits.json`)

**Training sites:** the 4 v3 sites (BUSI, BUS_UCLM, BUS_BRA, BrEaST).
- Fold `ALL` trains on all 4, split by patient 85/15 within each site (seed 20261205).
- `source_val` (15 %) is used only for temperature and the source threshold.

**Fresh external sites (primary test; never used for any earlier decision).** Both are from
BUS-CoT (figshare doi 10.6084/m9.figshare.29036876, 2025), an aggregate dataset:

| site | images (benign / malignant) | patients | notes |
|---|---|---|---|
| BUDIAT | 108 / 54 | 162 | the UDIAT "Dataset B" (Spain), as redistributed in BUS-CoT |
| TUHD | 195 / 277 | 264 | as labelled in BUS-CoT; origin per the BUS-CoT paper |

- Each site is split by patient: 20 % `target_calib` (site threshold only), 80 % `target_eval`
  (all reported fresh metrics).
- Excluded from BUS-CoT:
  - its BUSI and BUSBRA subsets (already in training);
  - its web-scraped subsets (TFUSL, ROCO, "Web data": no licence, no patient structure).
- **Overlap checks:** no byte-identical image, and no dHash near-duplicate. The minimum distance
  from any fresh image to any training image is 59 of 256 bits; the threshold was 20.
- **Licence:** BUS-CoT declares no licence (the figshare licence field is empty). Use here is
  research evaluation without redistribution. **The authors must confirm the terms before
  publication.**

**LOSO folds (secondary replication):** identical to v3 (`data/v3_splits.json`). These sites were
used in v3 and S2, so LOSO results cannot confirm H1. They are reported as a consistency check.

## 3. Arms (`protocol/v4/arms_v4.yaml`); recipe = v3 (60 fixed epochs, final raw weights)

| arm | model | context suppression | distillation |
|---|---|---|---|
| T_convnext | ConvNeXt-Base, ImageNet-22k (88 M params), lr 5e-5 | no | n/a (teacher) |
| S_base | MobileViTv3-S + 1×1 lesion head, mask loss λ 0.5 (= V3_seg) | no | no |
| S_ctx | as S_base | **train:** p = 0.5 per lesion image, outside of the GT mask dilated 11 px → per-channel mean. **Inference:** own lesion map (sigmoid > 0.5, dilated 11 px); whole image kept if no pixel > 0.5 | no |
| S_kd | as S_base | no | α = 0.5, T = 2; teacher = T_convnext of the same fold and seed, on the same augmented batch |
| S_kd_ctx | as S_base | as S_ctx | as S_kd |

- All values are fixed a priori (common defaults; teacher lr = half the student lr); none was
  tuned.
- **Runs:** 5 folds (ALL + 4 LOSO) × 3 seeds (11, 22, 33): 15 teacher + 60 student = 75 runs.
  Students start after their teacher (Slurm dependency).
- Every student is scored in `full` mode, and also in `ctx` mode (it has a lesion head).

## 4. Endpoints

- **Primary metric:** malignant-vs-benign ROC AUC on the fresh sites' `target_eval`. Site value =
  mean over 3 seeds; reported value = mean over BUDIAT and TUHD (equal weight).
- **Co-primary comparisons** (paired by seed and patient; **97.5 % CIs**, Bonferroni for 2):
  - **P1 (H1):** S_ctx in ctx mode − S_base in full mode.
  - **P2 (H2):** S_kd in full mode − S_base in full mode.
- **Claims:**
  - H1 is supported only if the P1 CI excludes 0 in favour of S_ctx.
  - H2 is supported only if the P2 CI excludes 0 in favour of S_kd.
- **Secondary (reported whatever the outcome, 95 % CIs, no decision):**
  - comparisons:
    - S_kd_ctx|ctx − S_base|full;
    - S_base|ctx − S_base|full (inference-only suppression);
    - S_kd_ctx|ctx − S_kd|full;
    - S_kd_ctx|ctx − S_ctx|ctx;
    - S_ctx|full − S_base|full;
    - T_convnext − S_base;
    - S_kd − T_convnext;
  - per site;
  - sensitivity, specificity, PPV and F1 at the site and source thresholds (≥ 90 % sensitivity
    rule, as v3);
  - ECE;
  - the fraction of images where the lesion map found no lesion;
  - all of the above for the LOSO folds.

## 5. Analysis

`scripts/protocol_v4_results.py` → `results/protocol_v4/`.
- Metric functions are imported unchanged from `scripts/protocol_v3_results.py`.
- Two-level bootstrap with 2000 replicates (seed 20261206): seeds, then patients within each site.
- Every run, fold and seed is reported. A negative result is reported as "no detectable benefit on
  fresh external sites".

## 6. Pre-lock smoke tests

Smoke job 11392324: all 5 arms, 2 epochs on 64 images, plus one full-size epoch for the teacher
and S_kd_ctx.
- **Results:**
  - no errors;
  - a full epoch takes about 15 s for both the teacher and the KD student;
  - the KD loss is non-zero only in the KD arms, and the mask loss only in the students;
  - ctx-mode logits differ from full-mode logits for all images.
- **Two fixes to the analysis script before the lock:**
  - arm-name parsing now matches the longest name first. Before the fix, `S_kd_ctx_*` was read as
    arm `S_kd`.
  - the no-lesion-found fraction (§4) is now reported.
- Smoke results are not analysed.

## 7. Deviations

(none yet)
