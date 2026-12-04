# P1.1 — Group-aware BUSI split (v3)

Owner: John Dalton Gibson · 2026-12-02 · Builder: `scripts/build_busi_split_v3.py` ·
Manifest: `data/BUSI_split_v3.json` (copy: `audit/P1.1/BUSI_split_v3.json`)
**SHA-256 `24d847af14bfb30e0c6c3ac04dc1bf240d798424845c19fe3f8f1ad279f5644c`**

**Status: Done, with a documented limitation.** BUSI has no patient IDs. The split groups
images into proxy-patient clusters and never splits a cluster across partitions. Results on
it must be described as **"near-duplicate-grouped"**, not "patient-level".

## 1. Patient IDs: search for alternatives (2026-12-02)

| Dataset | Patient IDs | Classes | Usable as primary? |
|---|---|---|---|
| BUSI (Kaggle) | none | benign / malignant / normal | yes, with proxy grouping (this task) |
| BUS-BRA (Gómez-Flores et al., Med. Phys. 2024; 1,875 images, 1,064 patients) | yes (CSV) | benign / malignant only | no: no normal class |
| BrEaST-Lesions_USG (Sci. Data 2024; 256 patients, 1 image each) | yes | 154 benign / 98 malignant / 4 normal | no: too few normal |
| BUS-UCLM (Mendeley, 683 images, 38 patients) | yes (filename prefix, e.g. `ALWI_000`) | 174 benign / 90 malignant / 419 normal | no: it is our external test (E6). It now supports a **patient-level** external evaluation. |

Decision: keep BUSI as the primary dataset with proxy grouping. BUS-BRA can serve later as
an optional, patient-level external benign-vs-malignant check (P2.6/E6). That needs a new
Decision Log entry before anyone downloads it.

The published BUSI audits agree with ours. A Data in Brief letter reports large-scale
duplication. A leakage-aware benchmark reports that a random image-level split puts a
duplicate or same-patient image in train for 32.5 % of test images; we measured 34 % for v2.
Another audit removes **19 images in 8 conflicting-diagnosis components** and keeps 761
images in 579 groups. We independently get **19 images in 8 components** and 761 images in
**581 groups**.

## 2. Method

1. **Graph.** The nodes are the 780 raw images. Two images are joined by an edge if any of
   the following holds:
   - dHash Hamming distance ≤ 10 (224 edges). 0–8 is visually confirmed same scan (P0.5);
     9–10 is the gray zone, included to be conservative.
   - 64×64 grayscale thumbnail Pearson r ≥ 0.98 (125 edges; the criterion used in the literature).
   - Identical bytes (1 edge).
   - Manual merge from visual review (6 edges; `manual_merges.csv`, see §4).
2. **Groups** = connected components: 589 in total. Group sizes are 1 (438), 2 (115),
   3 (22), 4 (5) and 7 (1).
3. **Excluded:** the 8 groups that mix class labels, 19 images (decision D-P0.5-3):
   - benign 131/42 + malignant 51
   - benign 164/85 + malignant 52
   - benign 269 + normal 1
   - benign 333 + malignant 77/78
   - benign 399 + malignant 93
   - benign 406 + malignant 94
   - benign 433 + malignant 145
   - benign 437 + normal 34
4. **Assignment.** Within each class, groups are shuffled (seed 20261202), sorted largest
   first, and each is placed greedily into whichever partition is furthest below its
   70/15/15 target.
5. **Grouped CV.** 5 folds over the train + val groups with the same greedy procedure, for E5.

## 3. Result

| Partition | benign | malignant | normal | images | groups |
|---|---|---|---|---|---|
| train | 299 | 142 | 92 | 533 | 353 |
| val | 64 | 31 | 20 | 115 | 115 |
| test | 64 | 30 | 19 | 113 | 113 |
| excluded | | | | 19 | 8 |

Folds (validation part): 131 / 131 / 130 / 128 / 128 images. The folds are disjoint, contain
whole groups only, and cover exactly train + val. Materialised as symlinks to the raw images
in `datasets/BUSI_split_v3/{train,validation,test}/` and
`datasets/BUSI_split_v3_kfold/fold{0-4}/{train,validation}/`. The builder refuses to
overwrite them.

**Assertions in the builder (all pass):**
- partitions are disjoint;
- every image is accounted for (761 kept + 19 excluded = 780);
- no group is split;
- no mask file is included;
- no identical bytes, no thumbnail r ≥ 0.98 and no dHash ≤ 10 occur across any pair of
  partitions;
- folds are disjoint, group-pure, and equal to train ∪ val.

## 4. Residual-leak review

After the first build I reviewed by eye every cross-partition pair with dHash ≤ 12 (13 pairs)
and every pair with thumbnail r ≥ 0.90 (14 pairs) (`figures/residual_*.png`). Six were judged
to be the same lesion and added as manual merges (`manual_merges.csv`, with evidence):
- malignant 3 with the 4–9 series
- malignant 24/25
- benign 62/140
- malignant 139/207
- malignant 184/202
- benign 125/126

The rest show different lesions. Because the grouping can only catch what it sees, it is a
**lower bound** on true patient grouping: two different-looking views of one patient's lesion
can still sit in different partitions.

## 5. Status of the test set

v3 test is a new partition, never used as a test set. All of its images appeared in the
training or validation data of earlier April and July runs. Therefore:
- Every run for the paper is trained from the VOC checkpoint on v3 train only, so the new
  weights have never seen v3 test.
- The hyperparameter recipe (tune_05) was chosen in April/July on images that are now partly
  in v3 test. This is weak selection influence; state it as a limitation (P4.4).
- v3 test is opened **once**, after P1.3 locks the protocol and the configs are frozen. Every
  opening is logged in the protocol's test-access log.

## Acceptance criteria

- [x] Patient-ID availability checked, including alternative datasets. None exists for BUSI; the limitation is documented.
- [x] The split keeps every proxy-patient group in one partition, with assertions in code.
- [x] Manifest versioned and hashed; counts per class and partition reported.
- [x] Label-ambiguous images excluded and listed.

## Sources

- [BUS-BRA (PubMed)](https://pubmed.ncbi.nlm.nih.gov/37937827/)
- [BrEaST, Curated benchmark dataset (PMC)](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10830496/)
- [BUS-UCLM (Mendeley Data)](https://data.mendeley.com/datasets/7fvgj4jsp7)
- [Letter to the Editor on BUSI duplicates (PMC)](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10293973/)
- [Breast Ultrasound AI Under Dataset Shift: a patient-leakage-aware benchmark](https://opinvisindi.is/items/436637f1-2eb8-4bbe-8064-afc136105896)
- [Original BUSI descriptor (PMC)](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6906728/)
