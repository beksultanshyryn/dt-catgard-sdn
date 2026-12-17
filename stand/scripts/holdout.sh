#!/usr/bin/env bash
# Hold-out of later recordings: the models are trained on the runs recorded before FROM and tested
# on FROM and every later run of the data set (data.split.test_from), e.g. trained on r01-r16 of
# 13.10.2026 and tested on r17-r26 recorded the night after. Run from the repository root with the
# venv active (no root needed):
#
#   DATASET=stand_s2_26 FROM=r17 bash stand/scripts/holdout.sh
#
# Writes runs/$ROOT/<data set>/... and results/$ROOT/<data set>/tables.md (ROOT default holdout), so
# that the results of the split by time of the same data set are not overwritten.
# Environment (defaults in brackets): DATASET, FROM (required), CONFIG [configs/stand_offline.yaml],
# SEEDS [3], STEPS [train baselines report], ROOT [holdout], EXTRA_SET (extra --set overrides).
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
DATASET=${DATASET:?set DATASET, e.g. DATASET=stand_s2_26}; FROM=${FROM:?set FROM, e.g. FROM=r17}
CONFIG=${CONFIG:-configs/stand_offline.yaml}; SEEDS=${SEEDS:-3}; STEPS=${STEPS:-train baselines report}
ROOT=${ROOT:-holdout}; EXTRA_SET=${EXTRA_SET:-}
command -v dtcg >/dev/null || { echo "activate the venv first: source .venv/bin/activate"; exit 1; }
SET=(--set "data.dataset=$DATASET" "data.split.test_from=$FROM" "paths.runs_dir=runs/$ROOT"
     "paths.results_dir=results/$ROOT")
[ -n "$EXTRA_SET" ] && SET+=($EXTRA_SET)
echo "=== hold-out on $DATASET: test = runs from $FROM on, steps: $STEPS, seeds: $SEEDS -> results/$ROOT/$DATASET"
for step in $STEPS; do
  echo "=== $(date +%H:%M:%S) dtcg $step"
  case "$step" in
    train|baselines|robustness) dtcg "$step" --config "$CONFIG" --seeds "$SEEDS" "${SET[@]}" || echo "!!! dtcg $step failed";;
    ablation) dtcg ablation --config "$CONFIG" --seeds 1 "${SET[@]}" || echo "!!! dtcg ablation failed";;
    *) dtcg "$step" --config "$CONFIG" "${SET[@]}" || echo "!!! dtcg $step failed";;
  esac
done
echo "=== $(date +%H:%M:%S) done: results/$ROOT/$DATASET/tables.md"
