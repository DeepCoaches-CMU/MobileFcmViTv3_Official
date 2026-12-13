**Protocol v4 on the fresh external sites BUDIAT and TUHD (never used for any earlier decision). Models trained on BUSI, BUS-UCLM, BUS-BRA and BrEaST; 3 seeds. Values are the mean over the 2 sites of the mean over seeds, on 80 % of each site's patients [two-level bootstrap CI]. Co-primary comparisons P1 and P2 use 97.5 % CIs (Bonferroni), all others 95 %. ctx = context outside the model's own lesion map suppressed. * = CI excludes 0.**

| Unit / comparison | Malig. AUC | Sens. @site thr. | Spec. @site thr. | PPV @site thr. | Malig. F1 @site thr. | ECE (cal.) |
|---|---|---|---|---|---|---|
| S_base\|full (student, full image) | 82.9 [78.0, 87.5] | 91.1 [86.3, 94.9] | 42.3 [36.3, 48.7] | 56.6 [50.8, 62.6] | 68.3 [62.5, 73.5] | 14.4 [13.0, 19.5] |
| S_ctx\|ctx (ctx-trained student, ctx inference) | 74.3 [69.3, 79.3] | 93.4 [87.5, 97.4] | 25.6 [21.1, 30.2] | 51.5 [46.0, 57.1] | 64.9 [58.8, 70.2] | 20.5 [18.7, 26.2] |
| S_kd\|full (distilled student, full image) | 81.7 [76.9, 86.4] | 92.0 [88.1, 95.1] | 36.5 [29.7, 43.8] | 54.8 [49.0, 60.8] | 67.0 [61.2, 72.2] | 13.7 [12.9, 19.2] |
| S_kd_ctx\|ctx (distilled + ctx, ctx inference) | 76.1 [70.7, 80.9] | 89.9 [84.4, 94.3] | 36.6 [30.1, 43.0] | 54.2 [48.0, 60.1] | 66.9 [61.3, 71.7] | 20.2 [18.5, 26.1] |
| S_ctx\|full (ctx-trained student, full image) | 82.4 [77.6, 87.1] | 89.5 [85.0, 93.4] | 40.2 [32.0, 48.5] | 55.6 [49.3, 61.9] | 67.0 [60.9, 72.4] | 14.9 [13.5, 20.5] |
| S_base\|ctx (student, ctx inference only) | 75.8 [70.4, 80.7] | 83.9 [76.5, 91.4] | 51.8 [40.1, 62.2] | 60.5 [53.0, 68.4] | 70.0 [64.0, 75.5] | 24.8 [20.2, 30.5] |
| T_convnext\|full (ConvNeXt-B teacher) | 84.8 [80.1, 89.0] | 89.3 [84.5, 93.6] | 42.6 [30.0, 56.7] | 56.9 [49.9, 64.4] | 67.3 [61.1, 73.0] | 12.3 [10.8, 17.7] |
| Δ S_ctx\|ctx − S_base\|full (co-primary) | -8.6 [-13.3, -3.9] * | +2.3 [-3.3, +7.2] | -16.6 [-24.2, -9.4] * | -5.1 [-8.3, -2.2] * | -3.4 [-7.5, +0.8] | +6.1 [+2.6, +10.1] * |
| Δ S_kd\|full − S_base\|full (co-primary) | -1.2 [-4.0, +0.9] | +0.9 [-2.7, +4.6] | -5.8 [-12.1, +0.0] | -1.8 [-4.4, +0.7] | -1.3 [-4.3, +1.3] | -0.7 [-2.8, +2.4] |
| Δ S_kd_ctx\|ctx − S_base\|full | -6.9 [-11.2, -2.3] * | -1.2 [-5.1, +2.8] | -5.7 [-13.7, +1.4] | -2.4 [-5.7, +0.6] | -1.3 [-4.6, +1.8] | +5.9 [+2.7, +9.1] * |
| Δ S_base\|ctx − S_base\|full | -7.2 [-10.9, -3.7] * | -7.2 [-15.9, +1.5] | +9.5 [-2.9, +20.9] | +3.9 [-0.6, +9.1] | +1.7 [-2.7, +6.1] | +10.5 [+4.9, +13.8] * |
| Δ S_kd_ctx\|ctx − S_kd\|full | -5.7 [-10.1, -1.4] * | -2.1 [-6.5, +2.3] | +0.0 [-6.4, +5.9] | -0.6 [-3.4, +2.2] | -0.1 [-3.1, +3.1] | +6.6 [+3.0, +9.6] * |
| Δ S_kd_ctx\|ctx − S_ctx\|ctx | +1.8 [-2.2, +6.1] | -3.5 [-7.8, +0.5] | +10.9 [+3.8, +18.4] * | +2.7 [-0.1, +5.7] | +2.0 [-1.4, +5.5] | -0.2 [-3.4, +2.6] |
| Δ S_ctx\|full − S_base\|full | -0.6 [-3.5, +2.6] | -1.6 [-5.9, +2.5] | -2.1 [-10.3, +5.4] | -1.0 [-3.4, +1.5] | -1.2 [-4.0, +1.8] | +0.5 [-2.0, +3.6] |
| Δ T_convnext\|full − S_base\|full | +1.9 [-1.7, +5.4] | -1.9 [-7.0, +3.2] | +0.3 [-10.7, +12.9] | +0.3 [-3.7, +5.0] | -0.9 [-3.9, +2.4] | -2.1 [-5.3, +1.0] |
| Δ S_kd\|full − T_convnext\|full | -3.1 [-6.5, +0.3] | +2.8 [-2.0, +7.8] | -6.1 [-20.8, +5.8] | -2.1 [-7.3, +1.9] | -0.3 [-4.5, +3.2] | +1.4 [-1.0, +4.5] |
