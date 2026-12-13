# Protocol v4: operational deviations (kept out of the locked files)

## D1 (2026-12-04): infrastructure failure of the first teacher array; re-run unchanged

- **What happened:** the first teacher array (job 11392412, submitted 17:15) failed in all 15 tasks.
  - **Disk full.** The home file system (100 GB quota) filled to 0 bytes free. Each ConvNeXt
    `last.pth.tar` is about 1.05 GB. Tasks 1–4, 6 and 7 died with exit 1 at epochs 3–5, with no
    Python traceback (a write failure). Tasks 8–14 could not create their Slurm log (exit 0:53).
  - **Node fault.** Tasks 0 and 5 ran on babel-m5-32 and failed at start-up with
    "CUDA unknown error".
  - The dependent student array (job 11392413) never started and was cancelled.
- **Action:**
  - The partial outputs and the smoke outputs were moved, not deleted, to
    `/data/user_data/jgibson2/ultrascannet_data/v4_failed_attempt1/`. None is used in any
    analysis.
  - `runs_v4` is now a symlink to `/data/user_data/jgibson2/ultrascannet_data/runs_v4`.
  - Both arrays were resubmitted from scratch (teacher job 11392583, student job 11392584) with the identical locked code, configs and task
    files. The only change is the Slurm option `--exclude=babel-m5-32`, given on the command line.
- **Effect on the analysis:** none. No result had been produced, and no file in `LOCK.sha256`
  changed.

## D2 (2026-12-04): /data space; teacher checkpoints slimmed after DONE; task 4 re-run

- **What happened:** teacher task 4 (T_convnext BUSI seed 22) of job 11392583 failed at epoch 5
  while writing its checkpoint ("iostream error", disk full). The shared `/data` volume had
  13 GB free, and the 15 concurrent ConvNeXt runs each keep a 1.05 GB checkpoint plus a temporary
  copy while saving.
- **Actions:**
  - Deleted the `.pth.tar` files under `v4_failed_attempt1/` (unused failed and smoke runs). Their
    logs and JSON files are kept.
  - Removed task 4's partial temporary file. Its previous `last.pth.tar` (epoch 3) was intact, and
    the run resumes from it through the locked resume logic, exactly as for a Slurm preemption.
    It runs as job 11392776.
  - `protocol/v4/strip_teacher_ckpt.py` rewrites each finished teacher's `last.pth.tar` after
    DONE without the optimizer and scaler state. `cfg` and `state_dict` are verified identical
    before an atomic replace. Students read only those two keys.
  - The original student array 11392584 (afterok on 11392583) could never start, so it was
    cancelled. It was resubmitted as job 11392777 with `afterany:11392583:11392776`. Each student still
    asserts that its own teacher wrote DONE, so a missing teacher fails loudly.
- **Effect on the analysis:** none. The locked code, configs and task files are unchanged
  (LOCK verified).

## D3 (2026-12-13): shared /data volume full on 2026-12-04; unfinished runs resumed

- **What happened:** after D2, the shared `/data` volume filled up again. All 15 teacher runs (job
  11392583, plus re-run 11392776) and 30 of the 60 students (job 11392777) failed while writing
  checkpoints ("iostream error", "open file failed", Errno 512). The 30 distillation students
  (S_kd, S_kd_ctx) then failed their pre-registered check that their teacher had finished. 15
  students (S_base, S_ctx) finished normally, and they are kept unchanged.
- **Actions (2026-12-13, with 181 GB free on `/data`):**
  - Deleted 25 partial `.tmp` checkpoint files.
  - Checked all 28 remaining `last.pth.tar` files for zip integrity; none was corrupt.
  - Resubmitted the 15 teachers as job 11502214 and the 45 unfinished students as job 11502215
    (afterany:11502214). Runs with a checkpoint resume through the locked resume logic, exactly as after
    a preemption; the 32 runs without one start from scratch. `--exclude=babel-m5-32` is kept.
- **Effect on the analysis:** none planned. Code, configs and task files are unchanged (LOCK
  verified). Resumed runs are not bit-identical to uninterrupted ones, the same limitation already
  reported for preemption resumes.
