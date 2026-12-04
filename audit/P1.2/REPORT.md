# P1.2: Single-source evaluation from prediction CSVs

**Status:** DONE 2026-12-02 (uncommitted). Depends on P0.2 and P1.1.

## Deliverables

| File | Role |
|---|---|
| `mobilefcmvitv3/scripts/predict.py` | Checkpoint → per-sample CSV and `.meta.json`. Loads the weights recorded as selected (raw or EMA) and runs in FP32 with no AMP. The test split requires `--test_access_reason` and is appended to `protocol/test_access_log.csv`. Handles external sets with `--patient_regex` (BUS-UCLM). |
| `scripts/evaluate_predictions.py` | The only code path that turns predictions into reported numbers. `metrics` scores one CSV. `compare A B` gives an exact McNemar test and a paired group-bootstrap difference. `arms --a … --b …` gives a two-level bootstrap (groups, then seeds) for arm-level differences. |

CSV schema: `image_id, patient_id, path, sha256, true_label, true_name, pred_label, pred_name, prob_<class>…`

## Acceptance checks

| Criterion | Evidence |
|---|---|
| Confusion matrix has rows = true, cols = pred | JSON key `confusion_matrix_rows_true_cols_pred` |
| Cell sum = N | `assert cm.sum() == len(y)` (line 58). Also checked: no duplicate `image_id` (line 44), probabilities sum to 1 (line 48), `pred_label == argmax(probs)` (line 49). `compare` asserts the same images and the same labels. |
| Deterministic | Two runs on `P0.2_headline_ema_amp_oldval156.csv` give byte-identical JSON. SHA-256 `32d4c389…a07be6` (`evidence/run1.json`, `evidence/run2.json`). Bootstrap uses 2000 replicates with fixed seed 20261202. |
| Reproduces known numbers | On the P0.2 CSV the CM is `[[83,2,2],[6,36,0],[0,1,26]]` with acc 92.95, the paper's Fig. 2 and Table 2 values. See P0.2. |
| Works on v3 outputs | `evidence/E2_full_seed11_val.json`: n = 115 validation images in 115 patient groups. |
| Patient-level uncertainty | Bootstrap resamples **patient groups** (`patient_id`). A group spans several images only for multi-image groups in the training split. Validation and test groups in v3 are one image each, by construction of the P1.1 split. |

Old evaluation paths (`test.py`, `scripts/metrics_from_csv.py`, `generate_report_tables.py`) are
superseded and must not be used for reported numbers (Protocol §5).
