# Protocol v2: external

BUS-UCLM: 683 images, 38 patients; 15 models per arm (5 folds x 3 seeds).

| arm | macro_f1 | malignant_sensitivity | accuracy | balanced_accuracy | macro_roc_auc |
|---|---|---|---|---|---|
| V2_full | 39.4 ± 10.7 [32.4, 46.1] | 17.8 ± 12.6 [9.0, 28.4] | 46.9 ± 11.7 [38.6, 54.6] | 47.5 ± 6.9 [42.8, 52.6] | 76.5 ± 3.1 [71.5, 81.4] |
| V2_const | 41.2 ± 10.4 [33.7, 48.1] | 19.3 ± 13.5 [10.4, 30.2] | 48.9 ± 11.4 [40.4, 56.7] | 48.8 ± 6.8 [43.8, 54.3] | 76.7 ± 3.7 [71.5, 81.8] |
| V2_nofcm | 44.8 ± 8.4 [38.3, 50.8] | 46.7 ± 19.5 [32.2, 62.3] | 48.5 ± 11.5 [41.3, 55.6] | 52.5 ± 5.0 [47.0, 58.0] | 76.3 ± 3.3 [71.0, 81.4] |

| a − b | role | Δ macro_f1 | Δ malignant_sensitivity | Δ accuracy | Δ balanced_accuracy | Δ macro_roc_auc |
|---|---|---|---|---|---|---|
| V2_full − V2_nofcm | PRIMARY: corrected FCM vs no FCM | -5.4 [-11.5, +1.0] | -29.0 [-40.9, -18.1] * | -1.6 [-9.0, +5.9] | -5.0 [-9.2, -0.4] * | +0.3 [-1.9, +2.8] |
| V2_full − V2_const | secondary: spatial map vs uniform map (same parameters) | -1.8 [-4.9, +1.0] | -1.5 [-5.3, +1.5] | -2.0 [-5.9, +1.4] | -1.3 [-3.2, +0.3] | -0.2 [-1.1, +0.9] |
| V2_const − V2_nofcm | secondary: gating parameters alone | -3.5 [-10.0, +3.4] | -27.5 [-38.5, -17.5] * | +0.4 [-7.9, +8.5] | -3.7 [-7.9, +1.2] | +0.5 [-2.0, +3.2] |

`*` = 95 % CI excludes 0. Percentages; mean ± SD over runs [two-level bootstrap 95 % CI].
