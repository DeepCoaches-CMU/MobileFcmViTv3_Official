# P0.3 addendum — the backbone is not MobileViTv3-S, and pretrained weights only partly load

Found 2026-12-02 while building the matched no-FCM control for P2.1/P2.3. P0.3 verified
that the *BUSI-trained* checkpoints load strictly into the code, which they do. It did not
check how the *pretrained* (VOC / ImageNet) checkpoints load at initialisation. They load
only partially.

## Finding

The in-repo `MOBILEVITV3_S_CONFIG` (`mobilefcmvitv3/models/mobilevitv3_block.py`) uses
MobileViT-**v1**-S stage widths (96 / 128 / 160 channels, 640 expansion) with v3 blocks,
and it adds a bias to each block's local 1×1 conv. The official MobileViTv3-S (`small_v3`
in the vendored cvnets `config/mobilevit.py`; the checkpoints' `config.yaml` set
`number_heads: 4`) uses 128 / 256 / 320 channels, a 960 expansion and 4 attention heads,
with no bias on that conv. The repo model therefore matches no published architecture.

`load_pretrained()` keeps only the tensors whose name *and* shape match, and it does not
warn about the rest:

| Checkpoint | Backbone tensors loaded into the legacy model | Left at random init |
|---|---|---|
| VOC segmentation `mobilevitv3_S_voc_e50_7959` (all April/July "VOC" runs) | 220 / 312 | 83 shape mismatch + 9 absent, incl. most of layers 3–5 and `conv_1x1_exp` |
| ImageNet `mobilevitv3_S_e300_7930` (tune_09) | 221 / 312 | 88 shape mismatch + 3 absent |

**Consequence:** every BUSI model in this project, the headline model included, was
fine-tuned from a backbone whose deeper stages started from random weights. "Pretrained
MobileViTv3-S" in the paper is therefore wrong as a description of what was trained. Because
the BUSI-trained checkpoints load strictly, nobody noticed.

## Fix (backward compatible)

- Added `MOBILEVITV3_S_OFFICIAL_CONFIG` (cvnets `small_v3`, 4 heads, local 1×1 without bias,
  BatchNorm eps 1e-5). Select it with `MobileFCMViTv3(cfg='official')`, or `backbone: official`
  in a training config. The legacy config remains the default, so old checkpoints still load.
- The stage input channels and expansion width are now derived from the config instead of
  being hard-coded (64/96/128/160).
- Added `use_fcm=False` (the matched no-FCM control): the same class, backbone, expansion and
  head, with the FCM projection, clustering and fusion modules absent.

## Verification (2026-12-02)

1. **Legacy path unchanged.** Running `audit/P0.2/scripts/predict_old_val.py` with the original
   model files (from git HEAD) and with the modified files gives byte-identical CSVs for all 8
   combinations. Predictions also match the 2026-11-30 P0.2 files exactly. Probabilities from
   both today's runs differ from the 11-30 files by ≤ 2.8e-3; this comes from the environment,
   not the code, since the original code shows the same drift.
2. **Official path loads strictly.** The ImageNet checkpoint, with its own 1000-class head,
   loads into `MobileFCMViTv3(cfg='official', use_fcm=False, num_classes=1000)` with
   `strict=True` ("All keys matched").
3. **Official path is functionally correct.** On the reference photo
   `matplotlib/sample_data/grace_hopper.jpg` (resize 256, centre crop 224, [0,1] input as in
   cvnets) the top-5 ImageNet classes are 457 bow tie (0.30), 834 suit (0.16), 652 military
   uniform (0.10), 439 bearskin, and 451 bolo tie: the expected answer for this image. A
   miswired block would not produce this.
4. **Pretrained coverage, official config:** ImageNet 309/315 loaded; the 6 not loaded are
   exactly the new FCM projection, cluster centres, fusion and classifier tensors. VOC 303/315
   (`conv_1x1_exp` is absent from segmentation models).

| Model (224×224) | Params | FLOPs (torch counter) |
|---|---|---|
| legacy + FCM (paper / headline) | 3.712 M | 2.26 G |
| legacy, no FCM | 3.689 M | 2.26 G |
| **official + FCM** | **4.840 M** | **2.58 G** |
| **official, no FCM** | **4.806 M** | **2.57 G** |

## Decision (Decision Log D-P0.3-A1)

The rebuild experiments (P2.x) use the **official MobileViTv3-S backbone initialised from
the official ImageNet-1k checkpoint** for every MobileViTv3 arm. The light-CNN baseline also
starts from ImageNet, so every arm shares the same pretraining source. The legacy
architecture is kept as one reference arm ("as-published architecture") so the paper can
report what the change does. Paper claims about "MobileViTv3-S" and about parameter and FLOP
counts must be corrected (P4.4).
