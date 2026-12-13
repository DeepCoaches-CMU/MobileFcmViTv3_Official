# Reproducing the results (protocols v1, v2, v3, S2, v4)

All commands run from the repository root. Python 3.13, PyTorch 2.13 + CUDA 12.9.
The exact package list is in `audit/P4.3/requirements_lock.txt` (re-checked 2026-12-13: identical
to the environment used for v2–v4).

Sections 0–5 cover protocol v1 (BUSI). Sections 6–9 cover the later protocols; each has a
pre-registration and a hash lock in `protocol/<name>/`, and a report in `audit/`.

| protocol | question | report | numbers |
|---|---|---|---|
| v1 | MobileFCMViTv3 vs baselines on BUSI | `audit/P2/REPORT.md` | `results/protocol_v1/` |
| v2 | corrected FCM init, 5-fold CV | `audit/P2_v2/REPORT.md` | `results/protocol_v2/` |
| v3 | multi-site LOSO, mask-guided FCM | `audit/P2_v3/REPORT.md` | `results/protocol_v3/`, `results/protocol_v3_ref/` |
| S2 | shortcut / context-reliance audit | `audit/S2/REPORT.md` | `results/s2_shortcut/` |
| v4 | context suppression × distillation, fresh sites | `audit/P2_v4/REPORT.md` | `results/protocol_v4/` |

**In the repository:** code, configs, locked protocols, task files, Slurm scripts, manifests and
splits (with sha256 of every image), and for every run its `run_info*.json`, per-epoch
`train_log.jsonl`, `final.json` and per-image prediction CSVs. Every reported number can be
recomputed from these without a GPU (§4 and the analysis step of §6–§9).

**Not in the repository:** images (licences; download them as in §0 and §6) and model checkpoints
(about 1 GB each for the v4 teacher; regenerate by training). The v4 checkpoints are kept at
`/data/user_data/jgibson2/ultrascannet_data/runs_v4/` on the CMU Babel cluster.

## 0. Environment and data

```bash
python -m venv .venv && .venv/bin/pip install -r audit/P4.3/requirements_lock.txt
```
- BUSI (Al-Dhabyani et al. 2020) unpacked to `datasets/BUSI_raw/{benign,malignant,normal}`. Masks
  are ignored.
- BUS-UCLM (Vallez et al. 2025, Mendeley 7fvgj4jsp7): class folders under `datasets/BUS_UCLM_all/`.
- ImageNet MobileViTv3-S checkpoint (cvnets `mobilevitv3_S_e300_7930`) at the path in
  `protocol/configs/base_v1.yaml`.

## 1. Data audit and split (P0.5, P1.1)

```bash
python audit/P0.5/scripts/audit_dataset.py                   # near-duplicates and label conflicts
python scripts/build_busi_split_v3.py                        # data/BUSI_split_v3.json + symlinked folders
```
The manifest must hash to `24d847af14bfb30e0c6c3ac04dc1bf240d798424845c19fe3f8f1ad279f5644c`
(seed 20261202). Training refuses to start if it does not.

## 2. Train all 50 runs (P2)

```bash
./protocol/submit_v1.sh                 # Slurm array; or, one run at a time:
python protocol/run.py --arm E2_full --seed 11
```
Each run writes `runs/<RUN_ID>/` with `run_info.json`, `git_diff.patch`, per-epoch metrics, the
checkpoint (recording the selected raw or EMA weights) and `predictions/val.csv`.

## 3. Open the test set once (Protocol §6)

```bash
sbatch protocol/evaluate_test.sh        # refuses unless all 50 runs are finished; refuses a second run
```

## 4. Numbers, tables and figures (P1.2, P4.1)

```bash
for s in val test external; do python scripts/protocol_v1_results.py --split $s; done
python scripts/analyze_fcm.py --runs runs/E2_full_seed*_splitV3 runs/E2_full_ent_seed*_splitV3 --out audit/P2.2
python scripts/make_paper_assets.py     # -> paper_assets/
```

## 5. Deployment (P3)

```bash
python scripts/export_onnx.py --checkpoint runs/E2_full_seed22_splitV3/checkpoints/model_best.pth.tar \
    --out deploy/models/E2_full_seed22_splitV3 --parity_dir datasets/BUSI_split_v3/validation
python scripts/eval_onnx_variants.py --export deploy/models/E2_full_seed22_splitV3 \
    --images datasets/BUSI_split_v3/validation --manifest data/BUSI_split_v3.json --out audit/P3.3/val
python scripts/profile_pipeline.py --models deploy/models/E2_full_seed22_splitV3 --threads 1 4 \
    --out audit/P3.3/profile_server_cpu.json
python deploy/tools/prepare_assets.py --export deploy/models/E2_full_seed22_splitV3 --n 24
```
Then follow `deploy/android/README.md`.

## Verification (P4.3)

See `audit/P4.3/REPORT.md` for:
- the evaluation-stage regeneration check, a byte-level diff of the test results;
- the retraining check: E2_full seed 11 retrained from scratch and compared with the original. Training is statistically reproducible, not bit-identical.

## 6. Data for protocols v3, S2 and v4

Expected layout (all under the git-ignored `datasets/`):

| site | source | licence | put it at | sha256 of the download |
|---|---|---|---|---|
| BUSI | Kaggle `subhajournal/busi-breast-ultrasound-images-dataset` (`kaggle_data.py`) | see Kaggle page | `datasets/BUSI_raw/Dataset_BUSI_with_GT/` | n/a (images are hashed in the manifest) |
| BUS-UCLM | Mendeley 7fvgj4jsp7 | see the Mendeley page | `datasets2/BUSI_split{,_masks}/` via `scripts/split_bus_uclm.py` | n/a |
| BUS-BRA | Zenodo 10.5281/zenodo.8231412, `BUSBRA.zip` | CC BY 4.0 | unzip to `datasets/_downloads/busbra/x/` | `ba3e6ed19cc37c682d8d39e25435bbf8a555a12cb7e641b5f2117685c95580ff` |
| BrEaST | TCIA "BrEaST-Lesions_USG", Dec-15-2023 release | CC BY 4.0 | images zip unzipped to `datasets/_downloads/breast/x/`; clinical xlsx in `datasets/_downloads/breast/` | zip `c32e49cdfa54042e065582d0cb35978b5fc5e5b5e461b33bf773fb50cfdad355`; xlsx `89a8874496a6f1f93960390b963f7369b90f7e72ee08a738f2d17e37f5eff8bf` |
| BUDIAT, TUHD (v4 fresh sites) | BUS-CoT, figshare 10.6084/m9.figshare.29036876, `BUS-CoT.zip` | **none declared**; confirm with the authors | unzip to `datasets/_downloads/buscot/x/` | `71f1db7a8b4b290345cdc0310951e11dd26acba54d1e392fc2fe5f972bd3f8bc` |

```bash
python scripts/build_v3_manifest.py            # data/v3_manifest.csv  44ea7695…; data/v3_splits.json  cf38f638…
python scripts/extract_buscot_fresh_subset.py  # datasets/_downloads/buscot/fresh_subset.json  0a2c8824…
python scripts/build_v4_manifest.py            # data/v4_manifest.csv  51b138de…; data/v4_splits.json  fb19b5a6…
```
Each builder prints the sha256 of its outputs; they must match the committed files (checked
2026-12-13: all four rebuild byte-for-byte). The manifests record the sha256 of every image, so a
changed download is detected.

## 7. Protocol v2 (corrected FCM, 5-fold CV on BUSI)

Pre-registration `protocol/v2/Protocol_v2.md`, lock `protocol/v2/LOCK.sha256`.
```bash
sbatch slurm_scripts/smoke_v2.slurm             # 2-epoch smoke + determinism repeat (not analysed)
./protocol/v2/submit_v2.sh                      # 45 runs: tasks_v2.txt -> runs_v2/
sbatch slurm_scripts/fcm_probe_v2.slurm         # mechanism check -> audit/P2.2_v2/
python scripts/protocol_v2_results.py           # -> results/protocol_v2/{cv,external}/
```
**Exact v2 code.** Two shared files changed after the v2 lock (for v3), and the locked versions
were never committed on their own, so `protocol/v2/LOCK.sha256` fails on
`mobilefcmvitv3/models/mobilefcmvitv3_net.py` and `mobilefcmvitv3/scripts/train.py` at later
commits. Every v2 run saved the code it ran as a patch against commit `e85f36c`; the code part is
identical in all 45 runs. To get the exact v2 code (checked 2026-12-13: both files then match the
lock):
```bash
git worktree add ../v2_code e85f36c && cd ../v2_code
git apply --include='mobilefcmvitv3/*' \
    ../ultrascannet_reproduced/runs_v2/V2_const_fold0_seed11_splitV3/results/git_diff.patch
grep ' mobilefcmvitv3/' ../ultrascannet_reproduced/protocol/v2/LOCK.sha256 | sha256sum -c   # the two code files
```
The other v2 locked files (protocol, configs, task file, scripts) verify at the current commit:
`grep -v '^#' protocol/v2/LOCK.sha256 | grep -v ' mobilefcmvitv3/' | sha256sum -c`.
Each v2 run's `results/` folder also holds its `run_info*.json`, per-epoch metrics and
`git_diff*.patch`.

## 8. Protocol v3 (multi-site LOSO) and strategy 2 (shortcut audit)

Pre-registrations `protocol/v3/Protocol_v3.md` and `protocol/s2/Protocol_S2.md`, each with a lock.
```bash
sbatch slurm_scripts/smoke_v3.slurm
N=$(wc -l < protocol/v3/tasks_v3.txt); sbatch --array=0-$((N-1)) slurm_scripts/protocol_v3.slurm   # 48 runs -> runs_v3/
python protocol/v3/score_v2_reference.py        # BUSI-only reference (GPU) -> runs_v3_ref/
python scripts/protocol_v3_results.py           # -> results/protocol_v3/
python scripts/protocol_v3_results.py --runs_dir runs_v3_ref --out results/protocol_v3_ref
sbatch slurm_scripts/shortcut_s2.slurm          # S2: score + analyze -> results/s2_shortcut/
python protocol/s2/shortcut_audit.py examples   # example figure
```

## 9. Protocol v4 (context suppression × distillation, fresh external sites)

Pre-registration `protocol/v4/Protocol_v4.md`, lock `protocol/v4/LOCK.sha256`, operational
deviations `protocol/v4/DEVIATIONS.md`.
```bash
grep -v '^#' protocol/v4/LOCK.sha256 | sha256sum -c       # locked files unchanged
sbatch slurm_scripts/smoke_v4.slurm                        # not analysed
T=$(sbatch --parsable --array=0-14 --export=ALL,TASKS=protocol/v4/tasks_teacher.txt slurm_scripts/protocol_v4.slurm)
sbatch --array=0-59 --dependency=afterok:$T --export=ALL,TASKS=protocol/v4/tasks_student.txt slurm_scripts/protocol_v4.slurm
python scripts/protocol_v4_results.py                      # -> results/protocol_v4/ (about 7 min, CPU)
python scripts/make_paper_assets.py                        # -> table13_v4_fresh, table14_v4_loso, fig_v4_forest
```
- Students read their own teacher's `last.pth.tar`, so teachers must finish first.
- Each ConvNeXt teacher checkpoint is about 1 GB, plus a temporary copy while saving: keep at
  least 40 GB free for the 15 concurrent teachers. `protocol/v4/strip_teacher_ckpt.py` can slim
  finished teacher checkpoints (weights kept bit-identical).
- Interrupted runs resume from `last.pth.tar` when resubmitted; finished runs (with `DONE`) are
  skipped.
- Check (2026-12-13): re-running the analysis from the committed `runs_v4/` reproduces
  `results/protocol_v4/results.json` and `SUMMARY.md` byte-for-byte.
