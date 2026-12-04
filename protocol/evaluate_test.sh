#!/bin/bash
# Protocol v1 §6: the ONE test-set access. Submit with:  sbatch protocol/evaluate_test.sh
#
# For each of the 40 seed runs (not the CV fold runs, which are evaluated on their own
# fold validation for E5) it writes:
#   runs/<RUN_ID>/predictions/test.csv       v3 test split (113 images), logged to protocol/test_access_log.csv
#   runs/<RUN_ID>/predictions/external.csv   BUS-UCLM, 683 images, patient = filename prefix (E6)
#
# Guards: refuses to start unless all 50 protocol runs have finished (best.txt + val.csv), and
# refuses to run a second time (any test.csv already present). Partial outputs from an interrupted
# run are removed by hand and recorded in the Decision Log before re-running. Never re-run it
# to "improve" anything.
#SBATCH --job-name=pv1_test
#SBATCH --partition=preempt
#SBATCH --qos=preempt_qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=3:00:00
#SBATCH --output=/home/jgibson2/projects/ultrascannet_reproduced/slurm_logs/%x_%j.out
set -euo pipefail
cd /home/jgibson2/projects/ultrascannet_reproduced
export PYTHONPATH="$PWD"
PY=.venv/bin/python
REASON="Protocol v1 single test evaluation (Protocol.md §6), all runs frozen"

rid() {  # arm seed [fold]
  if [ -n "${3:-}" ]; then printf '%s_fold%s_seed%02d_splitV3' "$1" "$3" "$2"; else printf '%s_seed%02d_splitV3' "$1" "$2"; fi
}

missing=0; seed_runs=()
while read -r arm seed fold; do
  [ -z "$arm" ] && continue
  r=$(rid "$arm" "$seed" "${fold:-}")
  if [ ! -f "runs/$r/checkpoints/best.txt" ] || [ ! -f "runs/$r/predictions/val.csv" ]; then
    echo "NOT FINISHED: $r"; missing=1
  fi
  [ -z "${fold:-}" ] && seed_runs+=("$r")
done < <(sed 's/fold=//' protocol/tasks_v1.txt)
[ "$missing" = 0 ] || { echo "Refusing: not every protocol run has finished."; exit 1; }
if ls runs/*/predictions/test.csv >/dev/null 2>&1; then
  echo "Refusing: test predictions already exist (the test set is opened once)."; exit 1
fi
echo "Run list frozen: ${#seed_runs[@]} seed runs"
printf '%s\n' "${seed_runs[@]}" > protocol/frozen_run_list_v1.txt
sha256sum protocol/frozen_run_list_v1.txt

for r in "${seed_runs[@]}"; do
  ck=runs/$r/checkpoints/model_best.pth.tar
  $PY mobilefcmvitv3/scripts/predict.py --checkpoint "$ck" --split test --data_dir datasets/BUSI_split_v3 \
      --run_id "$r" --test_access_reason "$REASON" --out "runs/$r/predictions/test.csv"
  $PY mobilefcmvitv3/scripts/predict.py --checkpoint "$ck" --split all --data_dir datasets/BUS_UCLM_all \
      --patient_regex '^([A-Z]+)_' --run_id "$r" --out "runs/$r/predictions/external.csv"
done
echo "Done. Next: scripts/evaluate_predictions.py (Protocol §5)."
