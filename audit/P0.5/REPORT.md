# P0.5 — Dataset manifest and label audit

Owner: John Dalton Gibson · 2026-11-30 · Code: `scripts/audit_dataset.py` · Raw data:
`datasets/BUSI_raw/Dataset_BUSI_with_GT/` (Kaggle BUSI release)

**Status: Done.** Counts, masks and exact duplicates reconcile. The audit also found a
problem that changes the plan: **the v2 split leaks near-duplicate images across
partitions.** 41 of the 119 v2 test images (34 %) have a near-copy of the same scan in v2
train, and 10 near-duplicate pairs carry conflicting class labels. P1.1 has to build a
group-aware split.

## 1. Counts

| | benign | malignant | normal | total |
|---|---|---|---|---|
| Raw images | 437 | 210 | 133 | **780** |
| Paper Table 1 | 437 | 210 | 133 | 780 (matches) |
| Mask files | 454 | 211 | 133 | 798 |

- Every image has at least one mask, and every mask belongs to an image. 17 images have 2–3
  masks, one per lesion (`_mask_1`, `_mask_2`). There are no unexpected files.
- All 780 images are stored as 8-bit RGB PNGs of grayscale content. There are 639 distinct
  sizes, from 190 to 1048 px wide and 310 to 719 px tall.
- **Masks are excluded everywhere.** Neither manifest lists a mask, the split folders hold
  no mask files, and both `scripts/build_busi_split.py` and `setup_dataset.py` filter
  `_mask`. This matters because `BUSIDataset` loads every `.png` in a class folder.

## 2. Split manifests

| Manifest | SHA-256 (first 16) | Train | Val | Test | Excluded | Missing files | Same name in two partitions | Same bytes in two partitions |
|---|---|---|---|---|---|---|---|---|
| `data/BUSI_split.json` (April) | f725ef54048402… | 624 | 156 | none | 0 | 0 | 0 | **1** (the cross-class duplicate) |
| `data/BUSI_split_v2.json` (July) | 26bd4ef6765004… | 544 | 115 | 119 | 2 | 0 | 0 | 0 |
| Paper | | 545 | 115 | 120 | | | | |

- **The 780 → 778 difference.** v2 removed `benign (433).png` and `malignant (145).png`. They
  are byte-identical (the same file under two labels), so both were dropped as label-ambiguous.
  In the April split one was in train and the other in validation.
- **The paper's 545/115/120 split matches no manifest.** It is not 70/15/15 of 780
  (546/117/117) or of 778, and nothing in the code produces it. It is a description of a split
  that was never built (see P0.2).
- **Class weights.** The hard-coded `[0.595, 1.238, 1.955]` come from all 780 images.
  Recomputed from v2 train alone they are `[0.5945, 1.2420, 1.9498]`. The difference is
  numerically negligible, but the rule still applies: P1.3 must compute weights from the
  training partition, in code (C7).

## 3. Near-duplicates (new finding)

Method: a 64-bit difference hash (dHash, 9×8 grayscale) for every image and the Hamming
distance between every pair of the 780 images. The distance histogram is bimodal:

| Hamming distance | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Pairs | 30 | 34 | 56 | 37 | 32 | 13 | 4 | 4 | 3 | 4 | 7 | 7 | 17 | 39 | 81 |

**Visual check** (`figures/`). Every sampled pair at distance 0–8 is the same scan, re-cropped
or re-scaled, sometimes with caliper marks added or removed. That includes all 10
cross-class pairs. At distance 9–10, 3 of 5 sampled pairs show the same lesion in an
adjacent frame or view (the same patient) and 2 show different lesions. **Threshold used:
≤ 8 = confirmed near-duplicate; 9–10 = gray zone.**

Results at ≤ 8 (`near_duplicates.csv`):

- **213 near-duplicate pairs.** Only 1 is byte-identical. The builder's exact-hash
  deduplication cannot catch the rest.
- **10 cross-class pairs: the same image with conflicting labels.**

  | Pair | Distance | v2 partitions |
  |---|---|---|
  | benign 433 / malignant 145 | 0 (byte-identical) | excluded |
  | benign 131 / malignant 51 | 0 | val / train |
  | benign 164 / malignant 52 | 0 | train / train |
  | benign 85 / malignant 52 | 0 | test / train |
  | benign 437 / normal 34 | 0 | train / test |
  | benign 269 / normal 1 | 1 | train / test |
  | benign 406 / malignant 94 | 2 | train / test |
  | benign 399 / malignant 93 | 3 | test / train |
  | benign 333 / malignant 77 | 4 | train / train |
  | benign 42 / malignant 51 | 4 | train / train |

  BUSI provides no way to decide which label is correct. These are label-noise cases. A
  model that predicts the train-side label for a test image is "wrong" on the test label.
- **100 pairs straddle v2 partitions**: 47 test–train, 44 train–val, 9 test–val. **41 of the
  119 v2 test images have a near-copy in v2 train.** Test (and validation) accuracy on v2 is
  partly a memorisation score. The April split has the same problem (60 cross-partition pairs).

## 4. Patient identity

BUSI publishes no patient IDs. The paper's "600 patients" cannot be mapped to images.
Near-duplicate clusters are the best available proxy, because a copy or an adjacent frame
of the same lesion means the same patient. A proxy is a lower bound on grouping: two
different-looking images of one patient are not caught.

## Decisions (enter in the Decision Log)

| # | Decision | Reason | Consequence |
|---|---|---|---|
| D-P0.5-1 | Retire v2 as the evaluation split. | 34 % of v2 test images have a near-duplicate in train. v2 test was also viewed several times (P0.4). | P1.1 builds a new split. |
| D-P0.5-2 | Group images into **proxy-patient clusters** (connected components of near-duplicate pairs) and never split a cluster across partitions. | Same scan or same lesion implies the same patient. No real IDs exist. | P1.1 method. Claims must say "near-duplicate-grouped", not "patient-level". |
| D-P0.5-3 | Exclude every image in a cross-class near-duplicate cluster from train, val and test. | The label is ambiguous and cannot be resolved without the original clinical source. | About 20 images removed. Report the count. |
| D-P0.5-4 | Compute class weights from the training partition in code. | C7 | P1.3 / P2.5 |

## Acceptance criteria

- [x] Counts reconciled with the paper's Table 1 (437/210/133) and both manifests (780 → 778 explained).
- [x] Masks verifiably excluded from manifests, split folders and loaders.
- [x] Exact and cross-class duplicates listed with their split membership.
- [x] Near-duplicate leakage measured, visually confirmed, and its consequence recorded.
- [x] The paper's 545/115/120 split shown to be unreproducible.

## Files

`manifest_raw.csv` (one row per raw image: hashes, dHash, size, mask count, old/v2 partition),
`duplicates.csv`, `near_duplicates.csv`, `split_checks.json`, `summary.json`,
`figures/near_dup_*.png` and `figures/gray_zone_h9to10.png` (visual checks), `SHA256SUMS`.
