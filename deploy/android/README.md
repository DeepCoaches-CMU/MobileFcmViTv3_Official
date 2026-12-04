# BUSI classifier: Android app (P3.2 / P3.3)

A native Kotlin app for Android Studio that runs the exported model on-device with
**ONNX Runtime Mobile** (`com.microsoft.onnxruntime:onnxruntime-android:1.20.0`). It
exists to measure the deployed pipeline, not to diagnose: it is a research prototype, not
a medical device.

It does three things. Each writes a JSON report to
`/sdcard/Android/data/org.mobilefcmvit.busi/files/`.

| Button | What it measures |
|---|---|
| **Classify an image** | Pick an image. Shows class probabilities and the time for each stage: decode, preprocess, inference, postprocess, end-to-end. |
| **Parity test** | Runs the bundled validation images through the on-device pipeline and compares the probabilities with references the Python evaluation pipeline produced. It passes when every argmax agrees and max \|Δp\| < 1e-3 for fp32 (this validates the preprocessing port), or < 2e-2 for fp16/int8, whose ARM kernels legitimately differ from the x86 reference. This shows that the phone computes what the paper evaluated. |
| **Benchmark** | Median and p95 time per stage over the bundled images × 5 repeats, after warm-up, plus memory and device info, compared with the 500 ms target (R7). |

Pick the precision variant (`fp32`, `fp16`, `int8_dynamic`) and thread count (1/2/4) at the top.

## Preprocessing is bit-exact by design

Training and evaluation resize with PIL bicubic (antialiased), then centre-crop. Android's
`Bitmap` scaling is bilinear and would give different inputs. `Preprocess.kt` is a
line-by-line port of Pillow's `Resample.c`, using its fixed-point arithmetic and
torchvision's crop rounding (half-to-even). Its Python twin
(`deploy/tools/pil_resample_ref.py`) is verified **bit-exact** against PIL. The Kotlin file
itself has **not** been compiled on the cluster, since no Kotlin toolchain was allowed
there. The in-app parity test is what verifies it.

## Build and run in the Android Studio emulator

1. Prepare the model assets from the repo root (needs the project venv):
   ```bash
   # export the chosen trained model (FP32 / FP16 / INT8) and check parity vs PyTorch
   python scripts/export_onnx.py --checkpoint runs/<RUN_ID>/checkpoints/model_best.pth.tar \
       --out deploy/models/<RUN_ID> --parity_dir datasets/BUSI_split_v3/validation
   # copy it into the app with 24 VALIDATION reference images (never test)
   python deploy/tools/prepare_assets.py --export deploy/models/<RUN_ID> --n 24
   ```
   The assets folder already holds the trained deployment model `E2_full_seed22_splitV3`
   (P3.3) with 24 validation reference images, so you can skip this step.
2. Copy `deploy/android/` to your PC and open it in Android Studio (**File → Open**). If
   Android Studio asks for the Gradle wrapper, accept its offer to create it. The project
   expects Gradle 8.9, AGP 8.7.3 and Kotlin 2.0.21; if Android Studio proposes an upgrade, allow it.
3. Create an emulator (**Device Manager → Create device**, e.g. Pixel 7, API 34 **x86_64**
   image), then click **Run**.
4. In the app:
   - press **Parity test** first; it must say `PASS=true`;
   - then press **Benchmark** for each variant and thread count you want.
5. Collect the reports:
   ```bash
   adb pull /sdcard/Android/data/org.mobilefcmvit.busi/files/ ./p32_reports/
   ```
   Put them in `audit/P3.2/` and run `python scripts/summarize_device_reports.py audit/P3.2/`.

## What the emulator can and cannot show

- **Can:** that the app builds and runs, that on-device preprocessing and inference match
  the evaluated pipeline (parity), and that FP16/INT8 graphs execute and agree.
- **Cannot:** phone latency or memory. The emulator runs on your PC's CPU, and every report
  is flagged `is_emulator: true`. Closing **P3.2** needs the same benchmark on a **named
  physical Android device** (USB debugging → Run on device). The report records the
  manufacturer, model, SoC and Android version automatically.
