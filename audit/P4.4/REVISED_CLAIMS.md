# P4.4: Revised claims and limitations (draft text for the manuscript)

**Status:** DRAFT 2026-12-03, for the authors to edit.

Every number below comes from `paper_assets/` (P4.1); every claim is traced in the right-hand
column. Text marked **[PENDING P3.2]** must be filled in from the physical-phone run, or the
sentence deleted.

## 1. Claims that must be removed

| Old claim | Why |
|---|---|
| 92.95 % accuracy / 92.58 % F1 "on the held-out test set" | Validation set that also selected the checkpoint (P0.2) |
| "outperforms UltraScanNet (91.67 %) and Mamba Vision (91.02 %)" | Numbers come from other splits and protocols; UltraScanNet's row is copied from its own paper (P4.2) |
| "19.24 pp gain from fusing FCM with MobileViTv3" | Confounded, single-seed, wrong arithmetic. Matched result: +1.8 pp [−3.3, +6.6] |
| FCM as a fourth input channel; FCM "conditions transformer attention" | Not the implemented model (P0.3). The gate is non-functional (P2.2). |
| Six-step preprocessing; 1.59 s per image | Never implemented |
| 7.222 ms inference "meets deployment targets"; TFLite/Flutter app | GPU timing. The app is ONNX Runtime/Kotlin. Phone not yet measured. |
| "never confuses cancerous tissue with normal" | On test, 14/150 pooled malignant predictions were "normal" (9 %) |
| 1.176 GFLOPs | Those are GMACs. The deployed model has 4.84 M params, about 2.6 GFLOPs. |
| BUSI acquired on ACUSON X300 | GE LOGIQ E9 |

## 2. Revised abstract (draft)

> Breast ultrasound is a low-cost imaging modality that could support breast cancer triage in
> low-resource settings, if interpretation can run on commodity phones. We study a lightweight
> hybrid classifier, MobileFCMViTv3, that adds a learned soft-clustering (fuzzy c-means style)
> attention branch to a MobileViTv3-S backbone (4.84 M parameters). We evaluate it under a
> pre-registered protocol on BUSI. Proxy-patient groups are built from near-duplicate detection,
> because BUSI has no patient identifiers and contains near-duplicate images that leak across
> naive splits. Each arm is trained with 5 seeds, the checkpoint is selected on validation only,
> the test set is opened once, and uncertainty is estimated with a two-level patient/seed bootstrap.
> On the held-out test set (113 images), MobileFCMViTv3 reaches 74.5 ± 3.1 % macro-F1 and
> 77.3 ± 6.0 % malignant sensitivity. This is not distinguishable from the same backbone without
> the clustering branch (+1.8 pp macro-F1, 95 % CI −3.3 to +6.6) or from MobileNetV3-Large
> (+4.0 pp, CI −2.7 to +11.3). Analysis of the trained models shows why the branch adds nothing:
> its fusion gate stays at its initial values, so it never uses the cluster maps. On an external
> dataset from a different scanner (BUS-UCLM, 38 patients), all models degrade sharply
> (macro-F1 ≤ 49 %; MobileFCMViTv3 malignant sensitivity 21 %). The full pipeline runs in about
> 39 ms per image on a server CPU, and FP16 halves the model size (9.9 MB) without accuracy loss,
> while standard full-INT8 quantisation breaks the model. [PENDING P3.2: phone latency.] Our
> results argue against claims of high accuracy from small single-site breast-ultrasound
> benchmarks without patient-level splits and external validation.

## 3. Revised contributions

1. A leakage-controlled, pre-registered evaluation protocol for BUSI. It combines proxy-patient
   grouping from near-duplicate detection (213 near-duplicate pairs, 10 cross-label) with seeds,
   patient-level CIs and a single test access. Released with code. (P0.5, P1.1–P1.3)
2. A matched ablation of a feature-space soft-clustering attention branch, with an analysis of
   its trained behaviour that finds an initialisation bug and a non-functional gate. (P2.2, P2.3)
3. External validation on BUS-UCLM that exposes severe domain shift. (E6)
4. An on-device pipeline: ONNX Runtime Android app with a bit-exact port of the PIL
   preprocessing, a parity test, and an INT8 analysis showing that convolution quantisation
   breaks the model. (P3.1–P3.3)

The novelty claims ("no prior work …") are dropped.

## 4. Revised results statements (each traceable)

| Statement | Source |
|---|---|
| Test macro-F1 74.5 ± 3.1, accuracy 77.7 ± 2.8, malignant sensitivity 77.3 ± 6.0, macro AUC 90.3 ± 1.7 (5 seeds, n = 113) | table2 |
| FCM vs no-FCM: Δ macro-F1 +1.8 [−3.3, +6.6]; Δ malignant sensitivity −0.7 [−10.0, +9.3]. Grouped 5-fold CV agrees (mean Δ −0.1 pp, 2/5 folds favour FCM). | table3, results/protocol_v1/val |
| No arm comparison on BUSI test has a CI excluding 0 | table3 |
| Imbalance handling: no contrast significant. The balanced sampler with weighted CE has the highest malignant sensitivity (82.0 ± 5.6) at similar macro-F1. | table5 |
| External: macro-F1 47.0 ± 6.6, malignant sensitivity 21.1 ± 15.4 (E2_full) | table6 |
| Validation-to-test drop of 4.9–12.1 pp macro-F1 (E2_full 11.2), so validation numbers are optimistic | audit/P2/REPORT.md |
| FCM gate ≈ 0.50 (SD < 0.006); replacing membership maps by their mean changes 0/115 predictions in 10/10 models | audit/P2.2 |
| v2 (init fixed): CV Δ macro-F1 +2.1 [−0.5, +4.8]; mechanism check fails 15/15; external Δ malignant sensitivity −29.0 [−40.9, −18.1] | table8, table9, audit/P2_v2 |
| v3 multi-site LOSO (4 hospitals): AUC on unseen hospitals 72–76 (BUSI held out: 90); mask-guided FCM Δ AUC −0.2 [−2.3, +1.9], mechanism 0/12; specificity 25–50 % at 90 % sensitivity | table10–12, audit/P2_v3 |
| FP16 = FP32 on validation (0 discordant); MatMul-only INT8: 1 discordant of 115; full INT8: 43 % accuracy | audit/P3.3 |
| Server CPU end-to-end 38.9 ms (FP32, 1 thread); [PENDING P3.2] on <named phone> | table7 |

## 5. Revised limitations (draft)

- **No real patient IDs in BUSI.** Groups are proxies built from image similarity. Images of the
  same patient that do not look alike can still cross splits, so test performance may still be
  optimistic.
- **Small test set** (113 images, 30 malignant). CIs span about 15–30 pp for malignant
  sensitivity, so differences of a few points cannot be resolved.
- **Severe external degradation.** Performance on a second site and scanner is far below BUSI
  performance. The model is not fit for clinical use, and no clinical-utility claim is made.
- **Prior test exposure.** The v3 test images were part of the training and validation data of
  earlier, retired experiments, and the base recipe was tuned in those experiments. Protocol-v1
  models were trained only on v3 train, but recipe-level selection effects cannot be excluded.
- **FCM branch was non-functional** in all v1 models because of an initialisation bug. A
  pre-registered re-run with the init fixed (protocol v2, `audit/P2_v2/REPORT.md`) did not change
  this: the learned centers collapse to one axis and the gate still ignores the cluster maps
  (0/15 models pass the mechanism check). The primary CV difference is +2.1 pp macro-F1
  [−0.5, +4.8], which a uniform-map control reproduces. Clustering-guided attention was not
  achieved with this design and recipe. That is a finding about this module, not a refutation of
  the general idea.
- **Generalization to new hospitals** (protocols v3, S2, v4). On unseen hospitals in
  leave-one-site-out, the model ranks at AUC 72–76, and at 90 % malignant sensitivity specificity
  is only 25–50 % (`audit/P2_v3/REPORT.md`). The models use site-specific information outside
  the lesion (`audit/S2/REPORT.md`). Two pre-registered fixes failed on fresh external sites
  (`audit/P2_v4/REPORT.md`):
  - context suppression with the model's own lesion map: Δ AUC −8.6 [−13.3, −3.9], i.e. harmful;
  - distillation from a ConvNeXt-Base teacher: −1.2 [−4.0, +0.9].
- **BUS-CoT licence.** The fresh v4 sites come from BUS-CoT, whose licence field is empty. Its
  terms must be confirmed with the authors before publication.
- **Phone latency.** [PENDING P3.2: measured on <device>, Android <ver>; thermal throttling and
  low-end devices not evaluated.] Emulator results are not used.
- **Ground truth.** BUSI labels and masks have documented errors (2023 *Data in Brief* letter).
  No re-annotation was performed.
- **Retired evidence.** All results from the original submission are superseded. See the audit
  trail (`audit/`).

## 6. Decisions the authors must make

1. Title and framing. "MobileFCMViTv3: …" now presents a module that did not work. Options:
   (a) reframe as a rigorous re-evaluation or negative-result paper;
   (b) ~~run protocol v2 with the corrected FCM~~: **done 2026-12-04, negative** (see
   `audit/P2_v2/REPORT.md`). Option (a) is now the only framing the evidence supports.
2. Which deployment variant to report (FP16 recommended on size; decide after P3.2).
3. Resolve the 8 unverifiable references (P4.2).
