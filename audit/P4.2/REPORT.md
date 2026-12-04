# P4.2: Citation and claim audit of the submitted paper

**Status:** DONE 2026-12-03 (uncommitted).

**Input:** `43_MobileFCMViTv3_A_Lightweigh.pdf`, the user's copy (SHA-256 in `audit/P0.1/paper.sha256`).

**Method:** each reference was looked up by web search on 2026-12-03 (sources below). Each
factual or technical claim was checked against the code (P0.3), the evidence (P0.1/P0.2/P0.5)
and the protocol-v1 results (P2).

**Verdict codes:**

| code | meaning |
|---|---|
| **OK** | verified |
| **WRONG** | the reference exists, but a detail is wrong |
| **NOT FOUND** | no such publication could be located; treat as unverifiable or possibly fabricated until an author supplies a DOI |
| **PLACEHOLDER** | obviously not a real identifier |

## A. Reference list

| # | as cited | verdict | finding and fix |
|---|---|---|---|
| 1 | Abu-Abeel et al., *Diagnostics* 14(3) 285 (2024), ultrasound review | **NOT FOUND** | No such author or paper. It supports "sensitivity around 90 %". Replace it with a verifiable review or drop the number. |
| 2 | Al-Dhabyani et al., *Data in Brief* 28, 104863 (2020), BUSI | **OK** | 600 female patients aged 25–75, 780 images. **Add** the 2023 letter on BUSI duplicates and label issues (*Data in Brief*, doi 10.1016/j.dib.2023.109247). It corroborates our P0.5 near-duplicate finding and must be cited in the data section. |
| 3 | Amrane et al., *BSPC* 85, 104923 (2023), FCM for histopathology | **NOT FOUND** | Replace it with a verifiable FCM-in-medical-imaging reference, or keep only Bezdek [4]. |
| 4 | Bezdek, FCM, *Computers & Geosciences* 10(2–3) 191–203 (1984) | **OK** | Standard reference (Bezdek, Ehrlich & Full). Add the co-authors. |
| 5 | Jaafari et al., *Pattern Recognition Letters* 182, 44–51 (2026) | **NOT FOUND** | No trace of the paper. The cited year 2026 is also suspicious for a related-work claim. Remove it or replace it. |
| 6 | Jimenez-Gaona et al., "BraNet", *Applied Sciences* 14(7) 3102 (2024) | **WRONG** | The real paper is Jiménez-Gaona et al., "BraNet: a mobil application for breast image classification based on deep learning algorithms", *Med. Biol. Eng. Comput.* 62(9):2737–2756 (2024), doi 10.1007/s11517-024-03084-1. It uses a client–server architecture, so the app is **not** on-device. ResNet-18 has about 11.7 M parameters, not 25.2 M. Fix the venue and the description. |
| 7 | Karera et al., *African J. Radiology* 12(1) (2024), radiologist workforce | **NOT FOUND** | It supports "<1 radiologist per million, versus 47–110". Verifiable alternatives exist: Ghana has about 3 per million (Sarkodie et al., 2023), and Nigeria about 1.5–2 per million. Replace it and correct the numbers. |
| 8 | Kaushik & Sharma, *Comput. Biol. Med.* 175, 108510 (2025), MobileNetV3 for breast US | **NOT FOUND** | Remove it or replace it. |
| 9 | Loshchilov & Hutter, AdamW, ICLR 2019 | **OK** | |
| 10 | "Mahfoz, A., et al.: MobileViTv3 … arXiv:2501.00000 (2025)" | **PLACEHOLDER / WRONG** | MobileViTv3 is **Wadekar & Chaurasia**, "MobileViTv3: Mobile-Friendly Vision Transformer with Simple and Effective Fusion of Local, Global and Input Features", arXiv:2209.15159 (2022). Its fusion is **not** "cross-attention-based"; it is a 1×1-conv fusion of local and global features plus an input residual. Fix the authors, ID, year and description. |
| 11 | Mehta & Rastegari, MobileViT, ICLR 2022 | **OK** | "5.6 M parameters" matches MobileViT-S. |
| 12 | Perona & Malik, anisotropic diffusion, TPAMI 12(7) 1990 | **OK** | But that preprocessing is not implemented (see C3). |
| 13 | Pizer et al., adaptive histogram equalization, CVGIP 39(3) 1987 | **OK** | Same caveat: CLAHE is not implemented. |
| 14 | Rana et al., *IEEE Access* 13, 10234–10246 (2025), on-device CNN/MobileNet | **NOT FOUND** | The nearest real work is a 2024 *IEEE Access* paper on a lightweight CNN deployed on FPGA and Android for BUS. Replace it with a verified DOI. |
| 15 | Selvaraju et al., Grad-CAM, ICCV 2017 | **OK** | |
| 16 | Shorten & Khoshgoftaar, augmentation survey, *J. Big Data* 6, 2019 | **OK** | |
| 17 | Thanh et al., *Med. Image Anal.* 91, 103020 (2025), MobileViT-S for medical imaging | **NOT FOUND** | Remove it or replace it. |
| 18 | Vaswani et al., "Attention is all you need" (2017) | **OK** | Add the venue: NeurIPS 2017. |
| 19 | WHO breast cancer fact sheet (2021) | **OK (outdated)** | The current sheet gives 2.3 M diagnoses and 670 k deaths (2022). "One in eight female cancer diagnoses" is not what WHO states: breast cancer is about **1 in 4** female cancers (IARC). Update it. |

**Missing references** (needed for claims the paper makes):
- **UltraScanNet:** Laicu-Hausberger & Popa, *Electronics* 14(18):3633 (2025). Its published BUSI numbers (91.67 / 90.72 / 91.74 / 90.96) are **identical** to the paper's Table 2 row. So that row was copied from a different split and protocol (or, per P0.1, re-scored on the old 156-image validation set). It is not a comparison under the paper's conditions.
- **MambaVision:** Hatamizadeh & Kautz, CVPR 2025, arXiv:2407.08083.
- **BUSI duplicate and label issues:** the 2023 *Data in Brief* letter above.
- **BUS-UCLM** (if the external evaluation is reported): Vallez et al., *Physica Medica* 134 (2025), doi 10.1016/j.ejmp.2025.104993, with the Mendeley dataset 7fvgj4jsp7.
- **Vision Mamba on BUSI:** Nasiri-Sarvi et al., arXiv:2407.03552 (MICCAI 2024 workshop). Directly relevant prior work.

**Summary:** 8 of 19 references could not be verified: 1, 3, 5, 7, 8, 14 and 17 not found, and
10 is a placeholder. One more (6) has the wrong venue and description, and one (19) is outdated.
Reference [10], the backbone the paper is built on, is a placeholder with wrong authors. Every
unverifiable reference must be resolved by an author with a DOI, or removed, before any
resubmission.

## B. Claims vs code and evidence

| # | paper claim | finding | source |
|---|---|---|---|
| C1 | FCM map is "concatenated as a fourth input channel" (abstract, §1, §3.3, §6), with first-layer weights divided by 3 | **False for the model that produced the results.** The code does soft clustering in **feature space** on the 7×7 map and fuses it by gating (`F·(1+σ(W·U))`). Input is 3-channel. Fig. 1 itself says "[feature space]", so the paper contradicts itself. | P0.3 |
| C2 | FCM "conditions transformer attention" / "directs attention toward tissue boundaries" | **False.** FCM sits after the last transformer block. Its gate never trains (init bug) and is ≈ 0.5 constant; replacing the map changes 0 predictions. | P2.2 |
| C3 | Six-step preprocessing (greyscale, 5 % crop, anisotropic diffusion, CLAHE), 1.59 s per image | **Not implemented anywhere**; no code produces 1.59 s. Real preprocessing is a bicubic resize to 256, a centre crop to 224, and normalisation (about 3 ms). | P0.1, P0.3, P3.1 |
| C4 | Head: Dense(1024), ReLU, Dropout(0.1), Dense(3) | **False.** The code is GAP → Dropout → Linear(640→3). | P0.3 |
| C5 | "three MobileViTv3 blocks" | The code has 5 stages, 3 of them transformer stages. | P0.3 |
| C6 | 92.95 % accuracy "on the held-out test set" (Tables 2–3, Fig. 2) | **False.** These numbers are the model re-scored on the 156-image **validation** set that selected the checkpoint (Fig. 2 is titled "Epoch 0"). The 120-image test set never existed. | P0.1, P0.2 |
| C7 | Split 545/115/120 | Matches neither split manifest. No such run exists. | P0.1 |
| C8 | MobileViTv3-only 73.71 %, FCM-only 85.26 %, "19.24 pp gain over either component" | MV3-only is untraceable. FCM-only = 133/156 on the same validation set. The arithmetic is also wrong: 92.95 − 85.26 = 7.69 pp, not 19.24, so "over either" is false. The confounded ablation differs in recipe, not only in FCM. Under a matched protocol (5 seeds), the FCM effect is +1.8 pp [−3.3, +6.6]. | P0.1, P2 |
| C9 | 3.712 M params, 1.176 GFLOPs | Params are correct for the legacy config, but that config loaded only 220/312 pretrained tensors. 1.176 is **GMACs**, not GFLOPs; FLOPs are about 2.26 G. | P0.3 |
| C10 | 7.222 ms inference, meeting the mobile target | A single GPU timing, not a phone. Server CPU end-to-end is about 39 ms; phone is pending. | P0.1, P3.1 |
| C11 | "TFLite export", "Flutter-based Android application", "INT8" | No TFLite or Flutter code existed. The rebuilt app is ONNX Runtime/Kotlin. Full INT8 breaks the trained model (P3.3). | P0.3, P3.3 |
| C12 | Weighted-CE weights [0.595, 1.238, 1.955] | Computed on the **full** 780 images, test included. Protocol v1 uses training-split weights. | P1.3 |
| C13 | Class-aware sampler, minority-only augmentation, Mixup/CutMix α 0.4, "4×A100" | Recipe details do not match the configs that produced the numbers. Check each against `run_lineage.csv` before keeping any. | P0.4 |
| C14 | "Benign 6.70 % ± 8.14 % of image area… KS test p > 0.05" | No code or output produces these. Remove them or regenerate from masks. | P0.1 |
| C15 | "FCM computed per image after the split, so no leakage" | Moot (see C1), but the paper misses the real leak: near-duplicate images across splits. | P0.5 |
| C16 | BUSI from "ACUSON X300" (Limitations) | **Wrong.** BUSI was acquired on a GE LOGIQ E9 (Al-Dhabyani 2020). ACUSON S2000 is BUS-UCLM's scanner. | ref 2 |
| C17 | "Model never confuses cancerous tissue with normal" | It rests on one validation confusion matrix with 42 malignant images. It cannot be supported. | P0.2 |
| C18 | Contribution "no prior work…" (×2, §2) | Novelty must be narrowed: the input-channel claim (C1) does not describe the model, and soft-clustering attention in feature space has prior art. | P0.3 |

## Sources

- MobileViTv3 (arXiv:2209.15159): https://arxiv.org/abs/2209.15159v2
- BraNet (MBEC 2024): https://link.springer.com/10.1007/s11517-024-03084-1
- BUSI (Data in Brief 2020): https://pubmed.ncbi.nlm.nih.gov/31867417/
- BUSI duplicates letter (2023): https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10293973/
- UltraScanNet (Electronics 2025): https://www.mdpi.com/2079-9292/14/18/3633
- MambaVision (CVPR 2025): https://openaccess.thecvf.com/content/CVPR2025/html/Hatamizadeh_MambaVision_A_Hybrid_Mamba-Transformer_Vision_Backbone_CVPR_2025_paper.html
- Vision Mamba on BUSI: https://arxiv.org/abs/2407.03552v1
- BUS-UCLM (Mendeley): https://data.mendeley.com/datasets/7fvgj4jsp7
- WHO breast cancer fact sheet: https://www.who.int/News-Room/Fact-Sheets/detail/Breast-Cancer
- IARC 2024 release: https://www.iarc.who.int/wp-content/uploads/2024/02/pr345_E.pdf
- Ghana radiologist density: https://link.springer.com/article/10.1007/s12553-022-00663-w
- On-device BUS (IEEE Access 2024): https://doaj.org/article/e441340b1b8d40d2bdabe4548ffae110

"NOT FOUND" means a standard web search on 2026-12-03 found nothing. A co-author should still
check Google Scholar and the publisher sites before deleting a reference.
