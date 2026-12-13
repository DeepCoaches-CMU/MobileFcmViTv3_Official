# Strategy 2: shortcut / context-reliance audit of the protocol-v3 models

**Status:** DONE 2026-12-04 (uncommitted).
- Pre-registration: `protocol/s2/Protocol_S2.md`, locked by `protocol/s2/LOCK.sha256` before any
  model was scored. No deviations.
- Job 11392057 (16 min). Numbers: `results/s2_shortcut/{scores.csv,results.json,SUMMARY.md}`.
- Example conditions: `results/s2_shortcut/conditions_examples.png`.

**Pre-registered flag: YES.** For the primary arm (V3_nofcm), all 4 sites are flagged in_domain.
With the lesion and its rim erased, the models still separate malignant from benign well above
what the size of the erased hole explains.

## Primary arm V3_nofcm: malignant-vs-benign AUC (%) [95 % CI]

| setting | site | A original | B lesion erased | C erase control | D lesion only | size baseline | flag |
|---|---|---|---|---|---|---|---|
| in_domain | BUSI | 90.5 | 84.8 [79.0, 89.4] | 86.6 | 79.7 | 79.7 | yes (borderline: +5.1 over baseline) |
| in_domain | BUS_UCLM | 85.1 | 75.0 [64.8, 81.7] | 84.5 | 79.0 | 66.3 | yes |
| in_domain | BUS_BRA | 90.3 | 78.9 [75.4, 82.6] | 85.1 | 81.0 | 69.7 | yes |
| in_domain | BrEaST | 80.6 | 72.2 [64.2, 79.9] | 77.6 | 70.4 | 66.1 | yes |
| held_out | BUSI | 90.0 | 70.3 | 83.0 | 82.0 | 78.2 | n/a |
| held_out | BUS_UCLM | 77.5 | 56.1 | 69.4 | 74.1 | 67.7 | n/a |
| held_out | BUS_BRA | 75.2 | 75.7 | 72.8 | 65.1 | 73.0 | n/a |
| held_out | BrEaST | 76.0 | 71.2 | 77.1 | 76.7 | 70.0 | n/a |

All arms, with all CIs and the B − C and A − D differences: `results/s2_shortcut/SUMMARY.md`.

## Findings

1. **The models use non-lesion information on the sites they were trained on.**
   - In_domain, erasing the lesion costs only 6–12 AUC points (B vs A).
   - The remaining AUC (72–85) is 5–12 points above the hole-size baseline at every site.
   - Keeping only the lesion (D) also loses 6–11 points.
   - So the context outside the lesion and its 5 % rim carries real decision weight.
2. **That non-lesion information does not transfer to new hospitals.**
   - On held-out sites, AUC_B falls to or below the size baseline (BUS_UCLM 56.1 vs 67.7;
     BUSI 70.3 vs 78.2; BrEaST 71.2 vs 70.0; BUS_BRA 75.7 vs 73.0).
   - The non-lesion signal learned in training is site-specific. That fits markings, scanner
     presets or acquisition habits better than general anatomy, and it is one reason performance
     drops at new sites.
   - The audit cannot say which context is used. It may be legitimate (posterior shadowing beyond
     the rim) or a shortcut (calipers outside the rim, text, Doppler). The held-out collapse makes
     shortcut-like, site-specific cues the more likely explanation, but this is an inference.
3. **On BUS_BRA, the unseen-site model barely beats lesion size.** AUC 75.2 vs 73.0 for the
   region area alone.
4. **Models trained with lesion masks (V3_seg, V3_mgfcm) do better on lesion-only images of
   unseen hospitals than on the originals:**

   | arm | BUS_UCLM | BrEaST |
   |---|---|---|
   | V3_seg | 89.6 vs 80.4 (A − D −9.1 [−14.4, −4.4]) | n/a |
   | V3_mgfcm | 86.9 vs 79.8 (−7.1 [−11.9, −2.1]) | 80.0 vs 74.8 (−5.2 [−8.7, −1.8]) |

   Background around the lesion hurts external performance for these models. This holds for the
   plain mask head too, so it is an effect of **mask supervision, not of clustering**.
   - **Caveat:** this observation comes from held-out-site data. A method built on it (for
     example, classify after masking context with the model's own lesion map) must be tested
     under a new pre-registration and, ideally, on data not used here. It is a hypothesis, not a
     result.
5. **Colour overlays (BUS_UCLM, model-free, recorded before the lock).**
   - Overlays appear on 14 % of benign and 23 % of malignant images, but only 0.2 % of normal ones.
   - V3_nofcm models that did not hold out BUS_UCLM call 94–100 % of overlaid lesion images
     "lesion", vs 84–91 % of lesion images without an overlay.
   - This is consistent with some reliance on the overlay but not proof: overlaid lesions may
     simply be more obvious. One overlaid normal image is too few to test the reverse.

## Consequences

- **Per the pre-registered rule, the flag triggers a mitigation protocol, pre-registered
  separately.** The data support one concrete candidate: suppress context at training and
  inference, using the model's own lesion map so no human mask is needed at deployment.
  Because this idea came from held-out results, its confirmatory test needs a fresh
  pre-registration and new evaluation data.
- **For the paper:** "the models partly rely on site-specific, non-lesion image content, which
  does not transfer". This joins proxy grouping, the small test set and the external drop as a
  stated limitation, and it is a finding in its own right.
