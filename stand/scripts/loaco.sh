#!/usr/bin/env bash
# Leave-one-attack-class-out: every attack family in turn is left out of training and validation
# (data.split.exclude_classes: every window with a tick of the family in its input or forecast target
# is dropped there, so neither branch nor the encoder sees it), DT-CATGARD is trained and tested on the
# full test part of the split by time. stand/scripts/loaco_summary.py then gives, for the left-out
# family, the recall of the forecasting branch at the threshold ε (percentile of the residuals of the
# normal validation windows), what the classifier said on the same windows, and the same recall of the
# full model (trained on every class) for comparison. Run from the repository root with the venv
# active (no root needed; GPU, about 8 min per training):
#
#   DATASET=stand_s2_all bash stand/scripts/loaco.sh 2>&1 | tee runs/loaco_s2_all.log
#
# Environment (defaults in brackets): DATASET (required), CONFIG [configs/stand_offline.yaml],
# SEEDS [3], CLASSES [DDoS FlowTableSaturation ControlPlaneFlood PolicyViolation], ROOT [loaco],
# FULL [runs/$DATASET: the full model, dtcg train without exclusion], STEPS [train summary],
# EXTRA_SET (extra --set overrides, e.g. "train.epochs=1" for a dry run), GPU_JOBS [3] (families trained
# at the same time on the GPU; logs in runs/logs/$ROOT/$DATASET/).
# Writes runs/$ROOT/<class>/<data set>/dtcatgard/seed_NN/ and results/$ROOT/<data set>/summary.md.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
DATASET=${DATASET:?set DATASET, e.g. DATASET=stand_s2_all}
CONFIG=${CONFIG:-configs/stand_offline.yaml}; SEEDS=${SEEDS:-3}; ROOT=${ROOT:-loaco}
CLASSES=${CLASSES:-DDoS FlowTableSaturation ControlPlaneFlood PolicyViolation}
FULL=${FULL:-runs/$DATASET}; STEPS=${STEPS:-train summary}; EXTRA_SET=${EXTRA_SET:-}; PY=${DTCG_PYTHON:-python}
command -v dtcg >/dev/null || { echo "activate the venv first: source .venv/bin/activate"; exit 1; }
has() { case " $STEPS " in *" $1 "*) return 0;; esac; return 1; }
echo "=== leave-one-attack-class-out on $DATASET: $CLASSES; $SEEDS seeds; code $(git rev-parse --short HEAD 2>/dev/null)"
if has train; then
  # the families in parallel (GPU_JOBS at a time), each in its own directories
  CMDS=$(mktemp)
  for c in $CLASSES; do
    echo "dtcg train --config $CONFIG --seeds $SEEDS --set data.dataset=$DATASET data.split.exclude_classes=$c paths.runs_dir=runs/$ROOT/$c paths.results_dir=results/$ROOT/$c $EXTRA_SET" >> "$CMDS"
  done
  "$PY" stand/scripts/pjobs.py --jobs "${GPU_JOBS:-3}" --logs "runs/logs/$ROOT/$DATASET" --file "$CMDS"
  rm -f "$CMDS"
fi
if has summary; then
  "$PY" stand/scripts/loaco_summary.py --dataset "$DATASET" --root "runs/$ROOT" --full "$FULL" \
      --classes $CLASSES --out "results/$ROOT/$DATASET/summary.md"
fi
echo "=== $(date +%H:%M:%S) done: results/$ROOT/$DATASET/summary.md"
