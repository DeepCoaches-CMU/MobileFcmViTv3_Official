# P0.2 — The 120-vs-156 discrepancy

Owner: John Dalton Gibson · 2026-11-30 · Code at commit `9173699` plus the scripts in this folder ·
Environment: project `.venv` (torch 2.13.0+cu129, sklearn 1.9.0), NVIDIA L40S (babel-m5-16)

**Status: Done. Decision: RETIRE the paper's "held-out test" results (Table 2 "ours" row,
Table 3, Table 4 macro-AUC, Fig. 2).** They are validation-set results on the set that
selected the checkpoint. No 120-image test set ever existed.

## Question

The paper reports a 545/115/120 split and calls its results "held-out test" results on 120
images. Its confusion matrix (Fig. 2) sums to 156. Which images were scored, and can the
result be retained?

## What was done

1. **Checked the frozen inputs.** `data/BUSI_split.json`, the headline checkpoint and the
   April tune_05 checkpoint all match their SHA-256 in `audit/P0.1/inventory.csv`. The
   script asserts this before running.
2. **Rebuilt the 156 images** from `data/BUSI_split.json["val"]` (87 benign / 42 malignant /
   27 normal) against the raw Kaggle release `datasets/BUSI_raw/Dataset_BUSI_with_GT/`. All
   156 files exist. Each one's SHA-256 is recorded in the prediction CSVs. `datasets/BUSI_split/`
   was not used, since it was rebuilt in July.
3. **Ran the checkpoints** with the training script's own `build_model()`, the
   `tuning/tune_05_augmix.yaml` model arguments, strict weight loading, and the
   training-time validation transform (resize 256 bicubic, centre crop 224, ImageNet
   normalisation). There were 8 combinations:
   - 2 checkpoints: headline `checkpoints/mobilefcmvitv3_s_BUSI/model_best.pth.tar` (epoch 0)
     and April `tuning/tune_05_augmix_oldsplit/checkpoints/model_best.pth.tar` (epoch 65);
   - 2 weight sets: raw `state_dict` and `ema_state_dict`;
   - 2 precisions: AMP, as in training validation, and FP32.
4. **Recomputed every metric from the prediction CSV alone** with
   `scripts/metrics_from_csv.py`. Rows are true classes and columns predicted classes. The
   script checks that the matrix sums to N, that probabilities sum to 1, and that argmax
   equals the stored prediction.
5. **Searched for a 120-image evaluation.** Of the 117 W&B runs in
   `audit/P0.1/run_register_wandb.csv`, none has `eval_n` = 120. The logged sizes are 156
   (55 runs), 115 (25), 293 (6), 131 (6), 133 (4), 137 (2) and missing (19).

## Results

These predictions are new evidence, regenerated 2026-11-30 from the frozen checkpoints.
No original April prediction file exists.

| Checkpoint / weights | Confusion matrix (rows = true B/M/N) | Acc | Macro P | Macro R | Macro F1 | Macro AUC | CE loss |
|---|---|---|---|---|---|---|---|
| **headline, EMA** | **[[83,2,2],[6,36,0],[0,1,26]]** | **92.95** | **92.81** | **92.47** | **92.58** | **0.969** | **0.3155** |
| headline, raw | [[83,2,2],[8,34,0],[0,0,27]] | 92.31 | 92.92 | 92.12 | 92.29 | 0.969 | 0.2965 |
| April tune_05, raw | [[83,2,2],[6,36,0],[0,1,26]] | 92.95 | 92.81 | 92.47 | 92.58 | 0.969 | 0.3156 |
| April tune_05, EMA | [[84,2,1],[6,36,0],[2,1,24]] | 92.31 | 93.20 | 90.38 | 91.68 | 0.973 | 0.3110 |

AMP and FP32 give identical predictions in every combination; the table shows AMP. The
FP32 losses differ by at most 0.0004. Per-class values for the headline EMA weights:

| Class | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|
| benign | 0.933 | 0.954 | 0.943 | 0.951 |
| malignant | 0.923 | 0.857 | 0.889 | 0.962 |
| normal | 0.929 | 0.963 | 0.945 | 0.994 |

**Every paper number checked reproduces exactly** from the headline EMA weights on the 156
validation images: the Fig. 2 matrix; Table 2 92.95/92.81/92.47/92.58 and loss 0.315;
all 15 Table 3 per-class values; Table 4 macro-AUC 0.969.

The headline EMA predictions match the April tune_05 raw predictions on all 156 images
(largest probability difference 0.0013). The headline run reloaded tune_05's weights, and
its EMA copy (decay 0.9998) barely moved during the one epoch before the "best" checkpoint
was saved at epoch 0. **The paper's model is therefore tune_05's April model, scored on
tune_05's own selection set.**

## Explanation of the discrepancy

- **156** is the size of the old validation partition of `data/BUSI_split.json`
  (624 train / 156 val, no test partition). Fig. 2 and every Table 2/3/4 number are on it.
- **120** has no source. No manifest and no logged evaluation has a 120-image partition.
  The paper's 545/115/120 matches neither the old split (624/156) nor v2 (544/115/119,
  built 2026-07-21, after submission). It resembles a planned 70/15/15 split of 780 images
  that was never run.
- **"Held-out" is wrong.** The same 156 images chose tune_05's best epoch (epoch 65 by
  validation top-1) and then chose the headline checkpoint (epoch 0). This is selection-set
  performance and is optimistically biased.

## Decision (enter in the Decision Log)

| Field | Entry |
|---|---|
| Decision | Retire Table 2 (ours), Table 3, Table 4 macro-AUC and Fig. 2 as test evidence. Keep them only as "validation accuracy on the old 624/156 split" in the audit trail. |
| Reason | They are scored on the checkpoint-selection set; no 120-image test set existed. |
| Evidence | This report; `predictions/`; `metrics/`; `audit/P0.1/headline_trace.csv`; W&B `run-20260425_065747-149rh2m3`, `run-20260425_071258-2z1ie560`. |
| Consequence | The paper's split description (545/115/120) and "held-out test" wording must be corrected (P4.4). Test results must come from a locked split (P1.1/P1.3) and a single prediction file (P1.2). The baseline rows (MambaVision, "UltraScanNet") use the same 156 images and summaries only, so they are retired with it (P0.1 gaps item 3). |

## Acceptance criteria

- [x] Sample count reconciled with a documented cause (156 = old validation set; 120 never existed).
- [x] One per-sample prediction file reproduces the confusion matrix and all reported metrics.
- [x] Metrics are computed by a script from that file, not by hand.
- [x] Retain/retire decision recorded with its reason.

## Files

- `scripts/predict_old_val.py`: rebuilds the 156 images, checks hashes, writes 8 prediction CSVs.
- `scripts/metrics_from_csv.py`: metrics from one CSV. P1.2 should build on this.
- `predictions/P0.2_<ckpt>_<weights>_<precision>_oldval156.csv`. Schema: `image_id, patient_id`
  (empty, since BUSI has no patient IDs; see P1.1), `path, sha256, true_label, true_name,
  pred_label, pred_name, prob_benign, prob_malignant, prob_normal`.
- `metrics/*.json`: metrics for each CSV.
- `SHA256SUMS`: hashes of the CSVs and scripts.

Reproduce from the repo root:

```
.venv/bin/python audit/P0.2/scripts/predict_old_val.py
for f in audit/P0.2/predictions/*.csv; do
  .venv/bin/python audit/P0.2/scripts/metrics_from_csv.py $f --json audit/P0.2/metrics/$(basename $f .csv).json
done
```

## Note added 2026-12-02: reproducibility across environments

Rerunning `predict_old_val.py` on 2026-12-02 gives **identical predictions** and identical
metrics (confusion matrices and accuracies). The probabilities differ from the 2026-11-30
CSVs by at most 2.8e-3. The same drift appears with the unmodified model code from git
HEAD, so it comes from the run environment (GPU kernel selection or library state), not
from any code change. Conclusions are unaffected. Treat stored probabilities as
reproducible to about 1e-3, not bit-exactly.
