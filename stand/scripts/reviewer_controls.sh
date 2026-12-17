#!/usr/bin/env bash
# Controls for two questions of the reviewers (17.10.2026), on a data set whose models are trained already
# (after_series.sh):
#   twin    "Would the baselines do as well with the twin?" -- the five baselines on every input of
#           DT-CATGARD (train.baseline_inputs=full: traffic and twin-state features with their masks and the
#           freshness, no graph), saved as <model>_twin next to the other models; then report and
#           significance again (a new table and two new families of comparisons; the other numbers are
#           recomputed from the same files and do not change)
#   random  "Why do papers report 95-99.9 %?" -- the control split with shuffled windows
#           (data.split.mode=random: no gap, neighbouring windows in training and test): DT-CATGARD and the
#           baselines in runs/random_split, results/random_split; report, significance and the comparison
#           with the split by time (results/random_split/<data set>/split_compare.md)
# Run from the repository root with the venv active (GPU; GPU_JOBS seeds at a time):
#
#   DATASET=stand_v2_fig3_1 bash stand/scripts/reviewer_controls.sh 2>&1 | tee -a runs/controls_v2.log
#
# Environment (defaults in brackets): DATASET (required), CONFIG [configs/stand_offline.yaml], SEEDS [3],
# GPU_JOBS [3], STEPS [twin random].
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
DATASET=${DATASET:?set DATASET, e.g. DATASET=stand_v2_fig3_1}
CONFIG=${CONFIG:-configs/stand_offline.yaml}; SEEDS=${SEEDS:-3}; STEPS=${STEPS:-twin random}; PY=${DTCG_PYTHON:-python}
command -v dtcg >/dev/null || { echo "activate the venv first: source .venv/bin/activate"; exit 1; }
has() { case " $STEPS " in *" $1 "*) return 0;; esac; return 1; }
per_seed() {  # dtcg command, logs dir, --set overrides: one process per seed, GPU_JOBS at a time
  local cmd=$1 logs=$2 f; shift 2
  f=$(mktemp)
  for sd in $(seq 0 $((SEEDS - 1))); do
    echo "dtcg $cmd --config $CONFIG --seed-start $sd --seeds 1 --set data.dataset=$DATASET $*" >> "$f"
  done
  echo "=== $(date +%H:%M:%S) dtcg $cmd: $SEEDS seed(s), ${GPU_JOBS:-3} at a time ($*)"
  "$PY" stand/scripts/pjobs.py --jobs "${GPU_JOBS:-3}" --logs "$logs" --file "$f" || echo "!!! dtcg $cmd failed (see $logs)"
  rm -f "$f"
}
echo "=== $(date +%H:%M:%S) controls for the reviewers on $DATASET: $STEPS; code $(git rev-parse --short HEAD)"
if has twin; then
  per_seed baselines "runs/logs/$DATASET/baselines_twin" train.baseline_inputs=full
  dtcg report --config "$CONFIG" --set "data.dataset=$DATASET" || echo "!!! dtcg report failed"
  dtcg significance --config "$CONFIG" --set "data.dataset=$DATASET" || echo "!!! dtcg significance failed"
fi
if has random; then
  R=(data.split.mode=random paths.runs_dir=runs/random_split paths.results_dir=results/random_split)
  per_seed train "runs/logs/random_split/$DATASET/train" "${R[@]}"
  per_seed baselines "runs/logs/random_split/$DATASET/baselines" "${R[@]}"
  dtcg report --config "$CONFIG" --set "data.dataset=$DATASET" "${R[@]}" || echo "!!! dtcg report (random split) failed"
  dtcg significance --config "$CONFIG" --set "data.dataset=$DATASET" "${R[@]}" \
    || echo "!!! dtcg significance (random split) failed"
  "$PY" stand/scripts/split_compare.py --dataset "$DATASET" --out "results/random_split/$DATASET/split_compare.md" \
    || echo "!!! split_compare.py failed"
fi
echo "=== $(date +%H:%M:%S) done: results/$DATASET/tables.md$(has random && echo ", results/random_split/$DATASET/split_compare.md")"
