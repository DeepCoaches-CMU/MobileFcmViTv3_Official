# P2.2: What the FCM branch does (behaviour and stability across seeds)

**Status:** DONE 2026-12-02 (uncommitted). Validation images only; no test data used.
Inputs: E2_full and E2_full_ent, 5 seeds each, protocol v1. Script: `scripts/analyze_fcm.py`.
Outputs: `fcm_behaviour.json` (per run and per arm), `figures/membership_<run>.png`,
`proj_weight_drift.txt`, `run.log`.

## Specification (as implemented)

1. Features `F` (960×7×7, after `conv_1x1_exp`) pass through a 1×1 conv to 32 dimensions.
2. Each pixel gets a softmax membership over K = 3 learned centers, computed on L2-normalised
   vectors with τ = 1.
3. Fusion: `F · (1 + sigmoid(W·U + b))`, followed by GAP and a linear head.
4. Auxiliary losses: compactness, weighted by λ_clust = 0.1, and entropy, weighted by
   λ_entropy = 0 in E2_full and 0.1 in E2_full_ent.

Because features and centers are normalised, squared distances lie in [0, 4]. The largest
possible ratio between two memberships is therefore e⁴.

## Findings (identical pattern in all 10 runs)

| quantity | E2_full (5 seeds) | E2_full_ent (5 seeds) |
|---|---|---|
| centers | two centers identical (cos ≈ 1.000), third antipodal (cos ≈ −1.0) in 5/5 seeds | same in 4/5; seed 33 has partly distinct centers (cos 0.94) |
| effective clusters | 2 | 2 (seed 33: ≈2) |
| membership entropy H/log K | 0.56–0.60 | 0.42–0.55 |
| within-image spatial SD of U | 0.27 | 0.27–0.30 |
| gate SD within image | 0.0046–0.0049 | 0.0048–0.0052 |
| gate SD across images | ≤ 0.0011 | ≤ 0.0011 |
| predictions changed when U is replaced by its dataset mean | **0 / 115 in every seed** | **0 / 115 in every seed** |

1. **The membership map carries spatial information.** One cluster marks a lesion or central
   tissue region against background (figures). Memberships are not uniform, which corrects the
   2026-10 reading of the April checkpoints.
2. **The classifier does not use that information.** The gate `sigmoid(W·U + b)` is 0.50 ± 0.005
   everywhere. Replacing every membership map with the dataset-mean map changes no prediction in
   any of the 10 models.
3. **Root cause: an implementation bug.** `AttentionFusion.__init__` zero-initialises `proj`, as
   its docstring says. `MobileFCMViTv3.__init__` then calls `_init_weights()`
   (`mobilefcmvitv3_net.py:154`) after `_build_fcm`, which re-initialises every `Conv2d`, `proj`
   included, with Kaiming fan-out (std 0.046). After training, `proj.weight` std is still
   0.046–0.047 in all 15 FCM checkpoints, including the CV folds (`proj_weight_drift.txt`).
   The weights stay at their random initial values; with |W·U| ≈ 0.05, the gate is about 0.5.
   The bug is the same in the legacy/paper model.
4. **So, in the protocol-v1 runs, "FCM" amounts to a near-constant ×1.5 feature scaling plus
   per-channel noise of about 0.5 %.** Any E2_full − E2_nofcm difference (P2.3) measures this
   scaling and its effect on optimisation (it acts like a logit temperature or learning-rate
   change). It does not measure fuzzy clustering. P2.3 must be read this way.
5. **The entropy term (E2_full_ent) does not change this.** The centers still collapse in 4/5
   seeds, the gate is still constant, and the val difference against E2_full is −0.4 pp
   [−4.0, +3.0].
6. **The entropy-loss sign contradicts its docstring.** The docstring says the term is maximised
   to prevent collapse. The code adds +λ·H to the loss (`train.py:260`), which minimises entropy and makes
   assignments more confident. E2_full_ent is labelled accordingly in `arms_v1.yaml`. Moot while
   the gate is unused.
7. **The top-left feature cell is assigned to the minority cluster in every image shown.** This
   is likely the scanner-UI marker in the image corner. Minor.

## Implication and open decision (for the user, not taken)

Under protocol v1, a claim that "the FCM mechanism helps" cannot be supported, whatever P2.3
shows. A fair test of the *idea* needs a corrected implementation, i.e. `proj` zero-init that
survives `_init_weights`, or a higher learning rate for the branch, plus a check that the gate
actually varies. It would then be compared against E2_nofcm and a constant-gate control (this is
the P2.4 design). That is **protocol v2**: it needs a Decision Log entry, and its claims can use
only CV folds or new data, because the v1 test set will have been opened. P2.4 as specified
("only if P2.3 shows signal") is not triggered by v1.
