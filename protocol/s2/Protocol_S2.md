# Strategy 2: shortcut / context-reliance audit (pre-registration)

**Status:** locked by `protocol/s2/LOCK.sha256` before any model is scored.
- The example figure (`results/s2_shortcut/conditions_examples.png`) and the model-free overlay
  count below were produced before the lock.
- No model output was looked at.

## Question

Do the protocol-v3 models classify malignancy from the lesion, or from information outside it?
"Outside" covers on-screen markings, calipers, text and colour overlays, and anatomical context.

## Models and images

- **Models:** all 48 protocol-v3 models (4 arms × 4 held-out sites × 3 seeds), final weights. No
  retraining.
- **Images:** benign and malignant only (normal images have no lesion to erase), scored in two
  settings:
  - **in_domain:** each model's `source_val` images (unseen patients from its training sites),
    reported by site of origin. Shortcuts learned in training show up here.
  - **held_out:** each model's `target_eval` images (the unseen site).

## Conditions (`protocol/s2/shortcut_audit.py`; built at original resolution, then the standard val transform)

| | condition | what it keeps |
|---|---|---|
| A | original | everything |
| B | lesion erased: region R (lesion mask dilated by 5 % of min(H, W)) filled smoothly from its surroundings (multi-scale normalised convolution) | everything except the lesion and its immediate rim |
| C | erase control: the same-shaped region, mirrored to the opposite side (least overlap with R), filled identically | the lesion. Same artefact as B, elsewhere |
| D | lesion only: everything outside R set to the mean intensity outside R | lesion and rim only |

Calipers placed on the lesion border fall inside R. They are removed in B and kept in D.

## Metric and analysis

- Malignant-vs-benign ROC AUC of P(malignant), per model, per (arm, setting, site).
- Value = mean over models.
- 95 % CI: two-level bootstrap with 2000 replicates (seed 20261205): models, then patients within
  each model's image set.
- **Size baseline (model-free):** AUC of the erased-region area alone, taken in whichever
  direction is larger. This bounds what a model could get by reading the size of the hole in B.

**Pre-registered flag ("context reliance"), in_domain only:** set for a site when
- the lower 95 % CI bound of AUC_B is > 60, and
- the point AUC_B exceeds the size baseline by > 5 points.

**Reading rules:**
- **Primary arm:** V3_nofcm. The other arms are reported for completeness.
- **B − C:** a large drop from C to B means the lesion itself carries the decision. AUC_B near
  the size baseline means little non-lesion information is used.
- **A − D:** if D ≈ A, the lesion region alone suffices. A large A − D means context is used. That
  context can be legitimate (posterior shadowing, architectural distortion beyond the 5 % rim) or
  a shortcut. The audit cannot distinguish these, and will say so.
- A flag is a finding about **non-lesion reliance**, not proof of a marker shortcut.
- If any in_domain site is flagged for V3_nofcm, the follow-up is a mitigation protocol (for
  example, training with context-erased augmentation), pre-registered separately. The flag does
  not change any v3 result.

## Data fact recorded before the lock (model-free)

Colour overlays (Doppler or colour annotations: ≥ 0.1 % of pixels with RGB channel spread > 60):

| site | benign | malignant | normal |
|---|---|---|---|
| BUSI | 7/427 (1.6 %) | 0/203 | 0/131 |
| BUS_UCLM | 24/174 (13.8 %) | 21/90 (23.3 %) | **1/419 (0.2 %)** |
| BUS_BRA | 0/1268 | 0/607 | n/a |
| BrEaST | 0/154 | 0/98 | 0/4 |

- In BUS_UCLM a colour overlay almost implies "lesion present". That is a potential shortcut for
  normal-vs-lesion classification, which this audit does not test because it excludes normals.
- **Descriptive follow-up:** for models holding out a different site, 3-class predictions on
  BUS_UCLM source_val normal vs lesion images will be split by overlay presence. Not a decision
  criterion.

## Deviations

(none yet)
