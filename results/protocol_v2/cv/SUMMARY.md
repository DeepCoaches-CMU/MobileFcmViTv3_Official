# Protocol v2: cv

Grouped 5-fold CV over v3 train+val (648 images), 3 seeds per fold; final weights after 100 epochs; scored on each fold's held-out groups.

| arm | macro_f1 | malignant_sensitivity | accuracy | balanced_accuracy | macro_roc_auc |
|---|---|---|---|---|---|
| V2_full | 81.6 ± 3.1 [76.9, 85.0] | 87.3 ± 8.1 [81.5, 92.3] | 82.8 ± 2.8 [79.0, 86.4] | 82.7 ± 2.9 [78.7, 86.1] | 93.4 ± 1.7 [91.1, 95.5] |
| V2_const | 81.0 ± 3.5 [76.3, 84.4] | 86.7 ± 8.7 [80.9, 91.6] | 82.3 ± 3.1 [78.5, 85.8] | 81.8 ± 3.4 [77.7, 85.4] | 93.3 ± 1.7 [90.9, 95.4] |
| V2_nofcm | 79.5 ± 3.9 [74.7, 83.1] | 84.4 ± 9.0 [78.3, 89.8] | 81.1 ± 3.5 [77.6, 84.5] | 80.1 ± 4.0 [76.0, 83.8] | 92.7 ± 1.8 [90.4, 94.9] |

| a − b | role | Δ macro_f1 | Δ malignant_sensitivity | Δ accuracy | Δ balanced_accuracy | Δ macro_roc_auc |
|---|---|---|---|---|---|---|
| V2_full − V2_nofcm | PRIMARY: corrected FCM vs no FCM | +2.1 [-0.5, +4.8] (11/15 pairs) | +2.9 [+0.3, +5.8] * (10/15 pairs) | +1.7 [-0.7, +4.0] (9/15 pairs) | +2.6 [+0.2, +5.1] * (12/15 pairs) | +0.7 [-0.4, +1.7] (10/15 pairs) |
| V2_full − V2_const | secondary: spatial map vs uniform map (same parameters) | +0.6 [-0.6, +1.9] (9/15 pairs) | +0.6 [-1.0, +2.2] (3/15 pairs) | +0.5 [-0.7, +1.6] (7/15 pairs) | +0.8 [-0.5, +2.2] (9/15 pairs) | +0.1 [-0.6, +0.9] (6/15 pairs) |
| V2_const − V2_nofcm | secondary: gating parameters alone | +1.5 [-1.1, +4.1] (10/15 pairs) | +2.3 [-0.6, +5.4] (8/15 pairs) | +1.2 [-1.0, +3.4] (9/15 pairs) | +1.8 [-0.9, +4.4] (11/15 pairs) | +0.6 [-0.5, +1.7] (10/15 pairs) |

`*` = 95 % CI excludes 0. Percentages; mean ± SD over runs [two-level bootstrap 95 % CI].
