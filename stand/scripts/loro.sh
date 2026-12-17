#!/usr/bin/env bash
# Leave-one-run-out on a stand data set: every run of the data set in turn is the test part; the
# models are trained on the other runs (the last 12.5 % of them by time = validation). Run from the
# repository root with the venv active (no root needed):
#
#   DATASET=stand_s2_full bash stand/scripts/loro.sh
#
# Writes runs/loro/<data set>/run_<k>/... and results/loro/<data set>/run_<k>/tables.md for every
# run k, then results/loro/<data set>/summary.md (every fold and the mean over the folds).
# Environment (defaults in brackets): DATASET (required), CONFIG [configs/stand_offline.yaml],
# SEEDS [1] (seeds per fold), STEPS [train baselines], FOLDS [all runs, e.g. "0 2 4"],
# ROOT [loro] (runs/$ROOT and results/$ROOT instead of runs/loro, results/loro: a second evaluation
# of the same data set next to the first one), EXTRA_SET (extra --set overrides, e.g.
# "train.epochs=2" for a dry run), GPU_JOBS [3] (folds trained at the same time on the GPU; logs of
# every fold in runs/logs/$ROOT/$DATASET/).
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
DATASET=${DATASET:?set DATASET, e.g. DATASET=stand_s2_full}
CONFIG=${CONFIG:-configs/stand_offline.yaml}; SEEDS=${SEEDS:-1}; STEPS=${STEPS:-train baselines}
EXTRA_SET=${EXTRA_SET:-}; PY=${DTCG_PYTHON:-python}; ROOT=${ROOT:-loro}
command -v dtcg >/dev/null || { echo "activate the venv first: source .venv/bin/activate"; exit 1; }
DATA_DIR=$("$PY" -c "from dt_catgard.config import load_config; print(load_config('$CONFIG').paths.data_dir)")
N=$("$PY" -c "
from dt_catgard.data.store import TickDataset
ds = TickDataset.load('$DATA_DIR/$DATASET')
print(len(dict.fromkeys(ds.run_id.tolist())))") || exit 1
FOLDS=${FOLDS:-$(seq 0 $((N - 1)))}
echo "=== leave-one-run-out on $DATASET: $N runs, folds: $(echo $FOLDS), steps: $STEPS, seeds per fold: $SEEDS -> runs/$ROOT"
# folds in parallel (GPU_JOBS at a time; a fold is train + baselines + report, its own directories)
CMDS=$(mktemp)
for k in $FOLDS; do
  SET="--set data.dataset=$DATASET data.split.test_run=$k paths.runs_dir=runs/$ROOT/$DATASET/run_$k paths.results_dir=results/$ROOT/$DATASET/run_$k"
  [ -n "$EXTRA_SET" ] && SET="$SET $EXTRA_SET"
  line=""
  for step in $STEPS; do
    line="$line dtcg $step --config $CONFIG --seeds $SEEDS $SET || echo '!!! fold $k: dtcg $step failed';"
  done
  echo "$line dtcg report --config $CONFIG $SET >/dev/null 2>&1 || echo '!!! fold $k: report failed'" >> "$CMDS"
done
"$PY" stand/scripts/pjobs.py --jobs "${GPU_JOBS:-3}" --logs "runs/logs/$ROOT/$DATASET" --file "$CMDS"
rm -f "$CMDS"
"$PY" stand/scripts/loro_summary.py --dataset "$DATASET" --root "runs/$ROOT" --out "results/$ROOT"
