# Protocol v2: corrected FCM (pre-registered)

**Version:** v2. **Locked:** 2026-12-04, before any v2 training run. The SHA-256 hashes of the
locked files are in `protocol/v2/LOCK.sha256`.

**Decision:** D-P2.2-1, taken by the user on 2026-12-04 ("B"): test the corrected FCM with the
init fix only. The branch learning rate is unchanged, and the entropy term stays off
(λ_entropy = 0), so the sign question in P2.2 doesn't arise.

## 1. Question

Protocol v1 found no FCM benefit, but the FCM gate never trained. In every model it stayed at its
Kaiming initial values, because `_init_weights()` overwrote the intended zero init (P2.2). v2 asks:

- **Q1 (primary):** with the gate correctly zero-initialised, does the FCM branch improve
  classification over the matched no-FCM model?
- **Q2:** if it does, does the gain come from the **spatial** membership information, or from the
  extra gating parameters alone?

## 2. Data (no new test access)

- Grouped 5-fold CV over v3 train + validation: 648 images, folds from `data/BUSI_split_v3.json`
  (`datasets/BUSI_split_v3_kfold/fold{k}`). About 128–131 held-out images per fold, one proxy-patient
  group per held-out image.
- The v3 **test** set was opened once in v1 and is **not used** in v2 (Protocol v1 §6).
- External set: BUS-UCLM, 683 images from 38 patients, never used for training or selection.

## 3. Arms (`arms_v2.yaml`) and runs

| arm | change from `base_v2.yaml` |
|---|---|
| V2_full | `fcm_fix_init: true`: the fusion projection starts at zero (gate = 0.5 everywhere) and must learn to vary |
| V2_const | as V2_full, plus `fcm_const_membership: true`: the gate sees a uniform 1/K map. Same parameters, no spatial information. |
| V2_nofcm | `use_fcm: false` |

5 folds × seeds {11, 22, 33} = 15 runs per arm, 45 in total. RUN_ID =
`<arm>_fold<k>_seed<NN>_splitV3` under `runs_v2/`.

## 4. Training recipe

`base_v2.yaml` is `base_v1.yaml` with three changes:
- **Fixed 100 epochs** (cosine schedule over 100 epochs, 5 warm-up) and **no early stopping**.
- **The final raw weights are scored.** This removes the v1 bias of selecting a checkpoint on the
  same fold it is scored on.
- **Deterministic kernels:** `deterministic: true`, with `CUBLAS_WORKSPACE_CONFIG=:4096:8`.

The 100-epoch budget was chosen from the v1 selected epochs (median about 68, range 21–167). That
choice used v1 validation information. The v3 validation images are part of the v2 CV pool, so
this is a small recipe-level exposure, recorded here. Nothing else changes.

## 5. Analysis plan (`scripts/protocol_v2_results.py`)

**Metric per run:** macro-F1 and malignant sensitivity on the fold's held-out images. An arm's
score is the mean over the 5 folds × 3 seeds.

**Primary:** Δ = V2_full − V2_nofcm in CV macro-F1, paired by (fold, seed). Malignant sensitivity
is co-primary.
- 95 % CI: two-level bootstrap with 2000 replicates (seed 20261202). Each replicate resamples
  seeds with replacement and resamples proxy-patient groups within each fold.
- **"The corrected FCM helps"** is claimed only if both hold:
  - (a) the macro-F1 CI excludes 0 in favour of V2_full;
  - (b) the **mechanism check** passes on V2_full: mean within-image gate SD ≥ 0.02 (v1: 0.005),
    and replacing U by its dataset mean changes ≥ 1 % of held-out predictions (v1: 0 %). Both are
    measured with `scripts/analyze_fcm.py` on each fold's held-out images.

**Secondary (only interpreted if the primary is positive):**
- V2_full − V2_const: is the spatial map what matters?
- V2_const − V2_nofcm: effect of the gating parameters alone.

**External:** BUS-UCLM macro-F1 and malignant sensitivity per arm (mean over 15 models; CI
resamples patients, then models), plus V2_full − V2_nofcm. Reported as descriptive.

**Not comparable:** v1 E5 CV numbers, because v1 selected checkpoints on the scored fold. v1 and
v2 are reported side by side only with that caveat.

## 6. Reporting

Report every run, every fold and the mechanism numbers, whatever the outcome. A negative v2
result is reported as **"corrected implementation, still no detectable benefit"**.
