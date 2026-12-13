# Protocol v3: leave-one-site-out results

Held-out sites: BUS_UCLM, BUS_BRA, BrEaST. Each value = mean over sites of the mean over seeds, on the held-out site's target_eval patients (80 %). [two-level bootstrap 95 % CI]. Thresholds target 90 % malignant sensitivity.

| arm | Malig. AUC | Sens @site thr | Spec @site thr | PPV @site thr | F1 @site thr | Sens @source thr | Spec @source thr | ECE (cal.) | 3-class macro-F1 | 3-class acc. |
|---|---|---|---|---|---|---|---|---|---|---|
| V2ref | 73.4 [69.2, 77.4] | 89.3 [85.3, 92.5] | 30.8 [26.1, 35.8] | 33.3 [29.3, 37.8] | 47.0 [42.0, 52.2] | 60.6 [46.1, 74.5] | 65.0 [51.4, 78.3] | 12.9 [11.5, 16.7] | 49.4 [46.4, 54.3] | 51.8 [48.2, 55.1] |

| a − b | role | Δ Malig. AUC | Δ Sens @site thr | Δ Spec @site thr | Δ PPV @site thr | Δ F1 @site thr |
|---|---|---|---|---|---|---|

`*` = 95 % CI excludes 0.

## Per held-out site (mean ± SD over seeds)

| arm | site | Malig. AUC | Sens @site thr | Spec @site thr | PPV @site thr | F1 @site thr | Sens @source thr | Spec @source thr | ECE (cal.) | 3-class macro-F1 | 3-class acc. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| V2ref | BUS_UCLM | 73.9 ± 3.8 | 90.0 ± 8.2 | 32.7 ± 17.9 | 17.4 ± 3.8 | 28.8 ± 4.3 | 61.6 ± 33.0 | 59.8 ± 34.8 | 15.6 ± 9.0 | 46.8 ± 8.2 | 50.5 ± 10.9 |
| V2ref | BUS_BRA | 73.9 ± 2.5 | 90.3 ± 1.9 | 29.2 ± 5.4 | 38.3 ± 1.6 | 53.7 ± 1.5 | 60.5 ± 24.9 | 68.3 ± 23.1 | 9.2 ± 2.9 | 62.9 ± 3.1 | 60.3 ± 6.0 |
| V2ref | BrEaST | 72.5 ± 3.8 | 87.6 ± 6.6 | 30.5 ± 13.0 | 44.2 ± 3.3 | 58.5 ± 2.3 | 59.7 ± 26.4 | 66.9 ± 25.0 | 13.8 ± 4.0 | 38.5 ± 3.9 | 44.5 ± 6.9 |
