# P3.3: FP32 / FP16 / INT8 trade-off (deployment model)

**Status:** server-side DONE 2026-12-03 (uncommitted). On-device latency for the three variants
belongs to P3.2 and is still open (it needs a physical phone).

## Model chosen for deployment (validation-only rule)

`E2_full_seed22_splitV3` is the E2_full seed with the highest **validation** macro-F1 (87.2). The
choice used no test data. P2.3 would equally justify E2_nofcm; E2_full is kept because it is the
paper's model. The export lives in `deploy/models/E2_full_seed22_splitV3/`, which is gitignored.
Regenerate it with:

```
python scripts/export_onnx.py --checkpoint runs/E2_full_seed22_splitV3/checkpoints/model_best.pth.tar \
    --out deploy/models/E2_full_seed22_splitV3 --parity_dir datasets/BUSI_split_v3/validation
```

## INT8 recipe (decision D-P3.3-1)

| INT8 recipe | size | val argmax agreement with FP32 | val accuracy |
|---|---|---|---|
| dynamic, per-tensor, all ops (ONNX Runtime default; first export) | 5.3 MB | 0.44 | 43.5 % |
| dynamic, per-channel, all ops | 5.3 MB | 0.42 | 42.6 % |
| static QDQ, per-channel, calibrated on 64 **train** images | 5.9 MB | 0.18 | 17.4 % |
| **dynamic, MatMul/Gemm only (convolutions stay FP32)** | **10.9 MB** | **0.99** | **88.7 %** |

Quantising the convolutions destroys the trained model, while quantising only the transformer's
linear layers does not. The random-weight export in P3.1 hid this: its INT8 argmax agreement was
0.94. The cause was not investigated further.

The exporter now uses the MatMul/Gemm-only recipe and records it in `model_meta.json`
(`int8_recipe`). The recipe was chosen by validation agreement, so INT8 validation numbers are
slightly optimistic. The external set played no part in the choice.

Note on the paper: it plans "INT8 TFLite deployment" (§3.1, §6). Full INT8 is exactly the
configuration that fails here, so that plan needs this caveat.

## Accuracy (ONNX Runtime CPU)

Pipeline: `scripts/eval_onnx_variants.py` → `scripts/evaluate_predictions.py`. Per-sample CSVs and
JSON are in `val/` and `external/`.

The v3 test split was **not** reopened (Protocol §6). This checkpoint's FP32 test predictions
(PyTorch) are in `runs/E2_full_seed22_splitV3/predictions/test.csv`.

| set | variant | macro-F1 | malignant sens. | accuracy | macro AUC | vs FP32: discordant (variant right / FP32 right), McNemar p |
|---|---|---|---|---|---|---|
| validation (115) | fp32 | 87.2 | 90.3 | 87.8 | 96.0 | — |
| | fp16 | 87.2 | 90.3 | 87.8 | 96.0 | 0 / 0, p = 1 |
| | int8 | 87.9 | 90.3 | 88.7 | 96.1 | 1 / 0, p = 1 |
| BUS-UCLM (683 images, 38 patients) | fp32 | 45.3 | 7.8 | 58.3 | 76.6 | — |
| | fp16 | 45.4 | 7.8 | 58.4 | 76.6 | 1 / 0, p = 1 |
| | int8 | 44.2 | 5.6 | 58.0 | 76.5 | 3 / 5, p = 0.73 |

FP16 is equivalent to FP32. INT8 (MatMul-only) changes a handful of predictions, with no
detectable effect. The external rows repeat the G2 finding: this seed misses about 92 % of
BUS-UCLM malignancies.

## Latency and size (server CPU, AMD EPYC 9354; job 11365764; median / p95 ms)

| variant | size | threads | inference | end-to-end |
|---|---|---|---|---|
| fp32 | 19.5 MB | 1 | 31.8 / 32.0 | 38.9 / 42.7 |
| fp32 | | 4 | 20.5 / 20.7 | 27.6 / 31.1 |
| fp16 | 9.9 MB | 1 | 32.3 / 32.4 | 39.1 / 42.7 |
| fp16 | | 4 | 37.5 / 38.7 | 44.9 / 48.6 |
| int8 (MatMul-only) | 10.9 MB | 1 | 24.9 / 25.0 | 31.6 / 35.2 |
| int8 (MatMul-only) | | 4 | 20.0 / 20.1 | 26.8 / 30.3 |

Here four threads helped FP32. In P3.1, on a different node, they did not. Thread scaling varies
by node on the shared cluster and has to be measured on the phone.

Raw data: `profile_server_cpu.json`.

**Server-side recommendation:**
- FP16 halves the file size, to under the paper's 10 MB target, at no accuracy cost.
- INT8 (MatMul-only) is about 20 % faster single-threaded on x86, at no detectable accuracy cost,
  but at 10.9 MB it is just over the size target.
- The final choice belongs on the phone (ARM, P3.2): benchmark all three in the app.
