**Single-site vs multi-site training on the three sites the BUSI-only models never saw (mean over BUS-UCLM, BUS-BRA, BrEaST; descriptive, unpaired). Source threshold = chosen on the training sites for ≥ 90 % malignant sensitivity.**

| Training | Malig. AUC | Sens. @source thr. | Spec. @source thr. | Sens. @site thr. | Spec. @site thr. | 3-class acc. | ECE |
|---|---|---|---|---|---|---|---|
| BUSI-only (v2 V2_nofcm, 15 models) | 73.4 | 60.6 | 65.0 | 89.3 | 30.8 | 51.8 | 12.2 |
| Multi-site (V3_nofcm, 3 seeds per site) | 74.7 | 75.9 | 55.9 | 85.7 | 38.3 | 56.8 | 11.3 |
