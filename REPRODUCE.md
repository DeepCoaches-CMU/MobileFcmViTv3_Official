# Reproducing the protocol-v1 results

All commands run from the repository root. Python 3.13, PyTorch 2.13 + CUDA 12.9.
The exact package list is in `audit/P4.3/requirements_lock.txt`.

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
