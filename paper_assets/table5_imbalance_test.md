**Class-imbalance 2×2 on the v3 test set (class weights from the training split)**

| Recipe | Macro-F1 | Malig. sens. |
|---|---|---|
| natural sampler, CE | 78.1 ± 1.5 [70.2, 85.3] | 75.3 ± 3.0 [61.2, 88.0] |
| natural sampler, weighted CE (= E2_full) | 74.5 ± 3.1 [65.6, 82.6] | 77.3 ± 6.0 [61.5, 90.0] |
| balanced sampler, CE | 76.3 ± 5.7 [66.6, 84.8] | 78.7 ± 1.8 [64.5, 90.7] |
| balanced sampler, weighted CE | 75.5 ± 1.4 [67.4, 82.9] | 82.0 ± 5.6 [67.8, 93.3] |
