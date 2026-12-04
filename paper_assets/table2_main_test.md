**Held-out v3 test set (n = 113, 113 proxy-patient groups; 64/30/19). Mean ± SD over 5 seeds [two-level 95 % CI: groups, then seeds]. Opened once, after all training.**

| Model | Params (M) | Macro-F1 | Malig. sens. | Accuracy | Bal. acc. | Macro AUC |
|---|---|---|---|---|---|---|
| MobileFCMViTv3 (MobileViTv3-S + FCM) | 4.84 | 74.5 ± 3.1 [65.6, 82.6] | 77.3 ± 6.0 [61.5, 90.0] | 77.7 ± 2.8 [70.6, 85.0] | 76.7 ± 3.1 [67.8, 85.6] | 90.3 ± 1.7 [85.2, 94.9] |
| MobileViTv3-S (no FCM) | 4.81 | 72.7 ± 1.7 [64.1, 80.5] | 78.0 ± 4.5 [63.4, 90.5] | 75.4 ± 2.3 [68.3, 82.7] | 75.5 ± 1.7 [67.4, 83.6] | 90.1 ± 1.5 [85.3, 94.4] |
| MobileNetV3-Large | 4.21 | 70.6 ± 4.4 [61.3, 78.7] | 78.0 ± 5.6 [62.8, 90.4] | 73.8 ± 4.2 [65.8, 81.2] | 73.5 ± 4.2 [64.4, 82.1] | 88.2 ± 0.6 [82.4, 93.4] |
| As-published config (legacy backbone, VOC init) | 3.71 | 69.7 ± 2.8 [61.0, 77.7] | 78.0 ± 4.5 [64.0, 89.7] | 72.9 ± 2.7 [65.3, 80.0] | 72.5 ± 2.5 [63.7, 80.6] | 86.8 ± 1.8 [80.7, 91.9] |
