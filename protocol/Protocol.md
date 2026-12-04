# MobileFCMViTv3 rebuild: evaluation protocol v1

**Status: LOCKED 2026-12-02, before any protocol-v1 training run.** Changes need a new
version (v2) and a Decision Log entry; v1 results stay as they are. Owner: John Dalton
Gibson (research lead). Tasks: P1.3 (this document); it builds on P1.1 and P1.2.

## 1. Data

| Item | Value |
|---|---|
| Dataset | BUSI (Kaggle `Dataset_BUSI_with_GT`), 780 images, 3 classes; masks never used as inputs |
| Split manifest | `data/BUSI_split_v3.json`, SHA-256 `24d847af14bfb30e0c6c3ac04dc1bf240d798424845c19fe3f8f1ad279f5644c` (training refuses to start if the hash differs) |
| Partitions | train 533 (299/142/92), val 115 (64/31/20), test 113 (64/30/19); 19 label-ambiguous images excluded |
| Grouping | Proxy-patient groups (near-duplicate clusters; `audit/P1.1/REPORT.md`). A group never spans partitions. BUSI has **no patient IDs**: results are "near-duplicate-grouped", **not** "patient-level". |
| CV | 5 grouped folds over train+val (`datasets/BUSI_split_v3_kfold/`); test never included |
| External | BUS-UCLM: real patient codes from file names; never trained or tuned on (C10). The 2026-07 `tune_06_regdrop` model is excluded from external claims. |

## 2. Models and initialisation

- MobileViTv3 arms use the **official MobileViTv3-S** architecture (`backbone: official`),
  initialised from the official **ImageNet-1k** checkpoint, which loads fully. Input is raw
  [0, 1] RGB, as in the checkpoint's pretraining.
- The light-CNN baseline is timm `mobilenetv3_large_100`, ImageNet weights, ImageNet
  normalisation.
- The no-FCM control is the same class with `use_fcm: false`: the same backbone, expansion,
  head, recipe and initialisation, with the FCM modules absent.
- The legacy (as-published) architecture is a reference arm only (E0). Its pretrained weights
  load only partially (`audit/P0.3/ADDENDUM_backbone.md`).

## 3. Training recipe (locked)

`protocol/configs/base_v1.yaml` is the recipe of `mobilefcmvitv3/configs/ablation_base.yaml`,
frozen 2026-07-21, before any test access. It is not re-tuned. Its main settings:
- AdamW, lr 1e-4, cosine schedule, 300 epochs, warmup 5, patience 80, batch 32;
- mixup/cutmix 0.2, label smoothing 0.1, EMA 0.9998;
- inverse-frequency class weights **computed from the training partition**.

Arm overrides are in `protocol/arms_v1.yaml`, all specified before training:

| Arm | Question | Override |
|---|---|---|
| E2_full | main model | – |
| E2_nofcm | does FCM help? (P2.3, E2) | `use_fcm: false` |
| E1_mnv3 | light-CNN baseline (P2.1, E1) | timm MobileNetV3-L |
| E0_legacy | as-published architecture + VOC init | `backbone: legacy` |
| E2_full_ent | does an anti-collapse term change FCM behaviour? (P2.2) | `lambda_entropy: 0.1` |
| E4_nat_ce / E4_bal_ce / E4_bal_wce | imbalance 2×2 with E2_full (= natural + weighted CE) (P2.5, E4) | sampler × class weights |

**Seeds:** 11, 22, 33, 44, 55 for every arm. Every seed is reported; none is dropped.
**CV (E5):** E2_full and E2_nofcm, one run per fold, seed 11.

## 4. Model selection (validation only)

- Each epoch, raw and EMA weights are each scored on the validation partition. The selection
  key is **validation macro-F1**, ties broken by lower validation cross-entropy.
- The better of raw and EMA under that key is kept. The best epoch under the same key is saved.
- The checkpoint records `selected_weights`, `selection_metric` and `selection_key`.
  Evaluation always loads the recorded weights.
- No other choice (arm, epoch, threshold, TTA, calibration) uses the test split.
- The decision rule is argmax of the probabilities (no threshold tuning). TTA is not used.

## 5. Evaluation (P1.2, single source of truth)

1. `mobilefcmvitv3/scripts/predict.py` writes **one per-sample CSV** per checkpoint and split
   (FP32, deterministic). Schema: `image_id, patient_id, path, sha256, true_label, true_name,
   pred_label, pred_name, prob_<class>…`, plus a `.meta.json` sidecar with hashes.
2. `scripts/evaluate_predictions.py` computes **every reported number** from those CSVs:
   - confusion matrix (rows = true, columns = predicted, sum checked = N);
   - accuracy, balanced accuracy, macro precision, recall and F1;
   - per-class precision, sensitivity, specificity, F1 and ROC AUC; macro AUC; log loss;
   - **malignant sensitivity** (clinical primary endpoint), always reported;
   - N and per-class support with every table.
3. **Uncertainty:**
   - single model: 95 % percentile bootstrap over **patient groups** (2000 replicates, seed 20261202);
   - arm comparisons: paired by seed, with a two-level bootstrap (groups, then seeds). Seeds are not patients;
   - pairwise: exact McNemar test.
4. Training-time validation metrics (AMP) are logs only. Reported numbers come from the FP32
   prediction CSVs.

**Primary comparison (pre-specified):** E2_full vs E2_nofcm on test macro-F1, with malignant
sensitivity as co-primary. Report the 5-seed mean, the paired difference and its two-level
95 % CI. "FCM helps" is claimed only if the CI of the difference excludes 0. Everything else
is secondary or exploratory.

## 6. Test-set access

- The test split is read only by `predict.py --split test --test_access_reason "…"`. Every
  read is appended to `protocol/test_access_log.csv`.
- Test predictions are generated **once**, for all runs together, after every protocol-v1
  run has finished and the run list is frozen (`protocol/evaluate_test.sh`).
- No configuration may be changed afterwards on the basis of test results. Any follow-up
  experiment is protocol v2 and must use the CV folds or a new data source for its claims.
- Known prior exposure: every v3 test image was part of the April/July training or
  validation data of **retired** models, and the base recipe was chosen in April/July on
  images that are now partly in v3 test. Protocol-v1 models are trained only on v3 train,
  starting from ImageNet weights.

## 7. Per-run evidence (saved automatically under `runs/<RUN_ID>/`)

- `results/run_info.json`: commit, `git_diff.patch` and its hash, resolved config, seed,
  host/GPU/Slurm job, manifest hash, counts, class weights.
- Per-epoch metric JSONs, `summary.csv`, `checkpoints/model_best.pth.tar` (with selection
  record), `predictions/val.csv` (and `test.csv` after §6).

Run ID: `<arm>_seed<NN>_splitV3`, or `<arm>_fold<k>_seed<NN>_splitV3` for CV runs.

## 8. Reporting rules

- Report every seed, with mean ± SD and the CIs from §5.
- Report N and class counts with every table.
- Never compare numbers from different test sets as if they were comparable: old 156-val, v2
  test and v3 test are different sets.
- Retired evidence (P0.2/P0.4) is cited only as history.
