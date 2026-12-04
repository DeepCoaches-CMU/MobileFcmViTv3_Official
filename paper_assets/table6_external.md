**External evaluation on BUS-UCLM (683 images, 38 patients, Siemens ACUSON S2000; never used for training or selection). CIs resample patients, then seeds.**

| Model | Macro-F1 | Malig. sens. | Accuracy | Bal. acc. | Macro AUC |
|---|---|---|---|---|---|
| MobileFCMViTv3 (MobileViTv3-S + FCM) | 47.0 ± 6.6 [39.9, 54.2] | 21.1 ± 15.4 [8.2, 37.5] | 56.1 ± 5.2 [48.4, 63.1] | 51.9 ± 5.0 [46.6, 58.2] | 77.2 ± 2.1 [71.8, 82.2] |
| MobileViTv3-S (no FCM) | 45.4 ± 8.4 [36.9, 53.3] | 36.7 ± 19.6 [19.0, 55.0] | 51.0 ± 12.4 [40.0, 61.1] | 51.7 ± 5.4 [45.6, 58.2] | 76.8 ± 3.0 [71.2, 82.0] |
| MobileNetV3-Large | 32.2 ± 8.6 [24.9, 39.4] | 47.3 ± 32.3 [22.7, 72.1] | 40.6 ± 16.7 [27.4, 53.6] | 39.4 ± 3.5 [35.4, 43.7] | 59.8 ± 2.9 [55.3, 64.2] |
| As-published config (legacy backbone, VOC init) | 24.5 ± 9.4 [16.1, 32.4] | 56.2 ± 34.5 [28.0, 83.3] | 32.5 ± 18.2 [19.0, 48.2] | 38.4 ± 4.5 [34.0, 44.5] | 63.1 ± 5.3 [57.4, 68.9] |
