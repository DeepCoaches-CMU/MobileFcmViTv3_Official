# P4.3: Reproducibility package and clean-run log

**Status:** DONE with one documented limitation, 2026-12-03 (uncommitted).

## Package

- `REPRODUCE.md` (repo root): every command, from raw data to the Android app.
- `audit/P4.3/requirements_lock.txt`: `pip freeze` of the environment. Python 3.13.15,
  torch 2.13.0+cu129.
- Per-run provenance: each `runs/<RUN_ID>/results/` holds `run_info.json` (commit, config,
  seed, host, GPU, manifest hash) and `git_diff.patch`.
- Hashes are in each audit folder's `SHA256SUMS`. Test access is logged in `protocol/test_access_log.csv`.

**Gap:** the code is not yet committed. A clean-checkout run is only possible after the user
commits, so the commit hash must be added here.

## Check 1: evaluation stage (predictions → every reported number)

`scripts/protocol_v1_results.py --split test` was re-run into a scratch folder and compared with
`results/protocol_v1/test/` using `diff -r`. **Byte-identical** (`eval_regen_test.txt`). The P1.2
determinism check gives the same result for single CSVs.

## Check 2: retraining (training → predictions)

E2_full seed 11 was retrained from scratch: Slurm job 11369183, node babel-w9-26, into
`runs_repro/`. It was compared with the original run (`repro_compare_val.json`).

| | original | retrain |
|---|---|---|
| epoch-0 train loss | 1.20098 | 1.19838 |
| selected epoch | 56 | 63 |
| val macro-F1 (selection) | 83.1 | 84.7 |
| retrain − original, val (FP32 predictions) | | acc +1.7, macro-F1 +1.5, malig. sens. −3.2 pp; 5 vs 3 discordant, McNemar p = 0.73 |

**Training is not bit-reproducible.** The two runs differ from the first epoch, with no restart
involved. `train.py` seeds Python, NumPy, torch and the DataLoader, and sets
`cudnn.benchmark = False`. It does **not** enable `torch.use_deterministic_algorithms`, and it
trains with AMP. Non-deterministic CUDA kernels (atomic adds in backward passes, etc.) therefore
make runs diverge.

In addition, 13 of the 50 protocol runs were preempted and resumed (`git_diff_restart*.patch`).
Resume restores model, optimiser, EMA and the epoch counter, but a resumed run's data order after
the restart differs from an uninterrupted run.

**Impact on the conclusions:**
- The retrain differs from the original by 1.5 pp of validation macro-F1. That is within the
  seed-to-seed SD of E2_full (1.7 pp val, 3.1 pp test).
- The protocol never relies on a single run. Every claim is a 5-seed mean with a two-level CI that
  includes seed variance, so this run-level noise is already part of the reported uncertainty.
- What does **not** reproduce exactly is an individual run's numbers, e.g. the deployed seed-22
  checkpoint. That checkpoint's hash is recorded in `model_meta.json`, and the checkpoint itself
  is the artifact to archive, not a recipe to re-derive it.

**Recommendation (protocol v2 only, not applied to v1):** add `torch.use_deterministic_algorithms(True)`
with `CUBLAS_WORKSPACE_CONFIG=:4096:8`, and save the RNG and sampler state in checkpoints so that
resumed runs match uninterrupted ones. The v1 code is frozen.

## Archive checklist for the user

1. Commit the code and audit folders, then record the hash here.
2. Archive `runs/*/checkpoints/model_best.pth.tar` (gitignored, about 50 × 40 MB) together with
   `data/BUSI_split_v3.json`, for example next to the P0.1 freeze archive.
3. Archive `deploy/models/E2_full_seed22_splitV3/`.
