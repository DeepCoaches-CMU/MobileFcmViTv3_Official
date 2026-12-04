# P3.1: Per-stage profiling of the inference pipeline (server CPU)

**Status:** DONE for the server-CPU reference, 2026-12-02 (uncommitted). P3.2 (named Android
device) is still open; see `deploy/android/README.md`.

## Setup

- Script: `scripts/profile_pipeline.py`. Slurm job 11364818 (`slurm_scripts/profile_p31.slurm`),
  dedicated allocation of 8 CPUs, host babel-m5-28, AMD EPYC 9354, ONNX Runtime CPUExecutionProvider.
- Pipeline timed per image:
  1. **decode**: PNG to RGB with PIL.
  2. **preprocess**: bicubic resize 256 → centre-crop 224 → tensor, exactly as in evaluation.
  3. **inference**: ONNX Runtime.
  4. **postprocess**: argmax.
  5. **end-to-end**: the sum.
- 40 validation images × 3 repeats = 120 timings per configuration, after warm-up. Median and
  p95 are reported. Each configuration runs in a fresh process.
- Models: arch-only exports from `scripts/export_onnx.py`. Weights are random, which does not
  change latency because the graph and the shapes are the same as the trained models.
- Raw data: `profile_server_cpu.json` (24 configurations), log `slurm_logs/p31_profile_11364818.out`.

## Results (ms, median / p95)

| model | params | variant | threads | inference | end-to-end | ONNX size |
|---|---|---|---|---|---|---|
| legacy_fcm (paper config) | 3.71 M | fp32 | 1 | 29.6 / 29.6 | 36.5 / 40.3 | 14.9 MB |
| official_fcm (E2_full) | 4.84 M | fp32 | 1 | 31.9 / 32.4 | 39.0 / 42.3 | 19.4 MB |
| official_nofcm (E2_nofcm) | 4.81 M | fp32 | 1 | 31.7 / 31.9 | 38.6 / 42.2 | 19.3 MB |
| mnv3 (E1, MobileNetV3-L) | 4.21 M | fp32 | 1 | 5.0 / 5.1 | 11.6 / 15.2 | 16.8 MB |
| official_fcm | | fp32 | 4 | 34.4 / 34.8 | 41.4 / 45.1 | |
| official_fcm | | fp16 | 1 | 40.9 / 41.2 | 47.9 / 51.6 | 9.8 MB |
| official_fcm | | int8_dynamic | 1 | 99.2 / 101.1 | 107.1 / 111.1 | 5.2 MB |
| official_fcm | | int8_dynamic | 4 | 75.7 / 76.4 | 82.6 / 86.8 | |

Every configuration is in the JSON. Decode takes about 3.9 ms and preprocessing about 3.0 ms in every configuration.

## Findings

1. **The FCM branch costs almost nothing at inference:** official_fcm vs official_nofcm differ by
   +0.1 ms (fp32, 1 thread). Its cost is therefore not an argument either way. Whether it helps is P2.3.
2. **The backbone, not the pipeline, dominates.** Decode plus preprocess take about 7 ms, against
   about 32 ms of inference. MobileNetV3-L infers about 6× faster on this CPU (5 ms).
3. **The paper's timing claims cannot be compared with these.** The paper's "7.222 ms" was one GPU
   timing (P0.1) and its "1.59 s" has no code. This table is a server-CPU reference only.
4. **On x86 CPU, FP16 and INT8 are slower than FP32.** ONNX Runtime CPU has no native FP16 kernels
   (it casts), and dynamic INT8 quantises activations at run time with x86 integer-conv kernels that
   are slow for these shapes. That says nothing about ARM phones, which is why P3.3 must be measured
   on the device.
5. **Four threads do not help the MobileViT models** (34.4 ms vs 31.9 ms at fp32). The many small
   transformer ops are dominated by threading overhead. Thread count must be tuned per device; the
   app benchmarks 1, 2 and 4.
6. **Memory: process-level peak RSS is about 870–920 MB, but that is mostly the Python/torch
   runtime**, which the profiling child imports for the evaluation transforms. The smallest model
   (mnv3) shows the same baseline. The share attributable to the model is the difference between
   configurations, which is at most a few tens of MB, about the ONNX file plus the arena. The
   meaningful memory figure comes from the Android app (native-heap allocation), in P3.2.

## Acceptance

Per-stage median and p95, plus memory, recorded with environment and raw data: **yes, for the server
CPU**. The deployment claim (R7, under 500 ms on a phone) is **not** established here. It needs P3.2
on a named physical device.
