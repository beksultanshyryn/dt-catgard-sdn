#!/usr/bin/env bash
# Retraining after the fix of the NaN gradients (commit 4fb55f9: the L2 term of (2.7) no longer
# penalises the direction v of the weight-normalised TCN convolutions). In order:
#   1. check of the fix on the frozen data set stand_s2_full: DT-CATGARD, 3 seeds, written to
#      runs/fixcheck and results/fixcheck (the frozen results stay as they are); stops here if a
#      batch is still skipped or training fails;
#   2. leave-one-run-out of the fixed DT-CATGARD on stand_s2_full, next to the evaluation of
#      13.10.2026 19:12 (runs/loro_fix, results/loro_fix; the baselines do not use the changed term);
#   3. stand_s2_all (all runs of series s2 that pass the offline check): DT-CATGARD and baselines
#      (3 seeds), ablation (1 seed), report, figures, split check;
#   4. leave-one-run-out on stand_s2_all (1 seed per fold).
# Run from the repository root (no root needed), best in tmux; takes hours (step 4 is the longest):
#
#   bash stand/scripts/retrain_s2.sh
#
# Overview in runs/retrain_s2.log, each step in runs/retrain_s2_<step>.log.
# Environment (defaults in brackets): FROZEN [stand_s2_full], ALL [stand_s2_all], SERIES [s2],
# CONFIG [configs/stand_offline.yaml], CHECK_SEEDS [3], SEEDS [3] (step 3), FOLDS [all runs],
# EXTRA (extra --set overrides for every training call, e.g. "train.epochs=1" for a dry run),
# STEPS [1 2 3 4].
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
[ -z "${VIRTUAL_ENV:-}" ] && [ -f .venv/bin/activate ] && source .venv/bin/activate
command -v dtcg >/dev/null || { echo "activate the venv first: source .venv/bin/activate"; exit 1; }
FROZEN=${FROZEN:-stand_s2_full}; ALL=${ALL:-stand_s2_all}; SERIES=${SERIES:-s2}
CONFIG=${CONFIG:-configs/stand_offline.yaml}; CHECK_SEEDS=${CHECK_SEEDS:-3}; SEEDS=${SEEDS:-3}
EXTRA=${EXTRA:-}; STEPS=${STEPS:-1 2 3 4}; PY=${DTCG_PYTHON:-python}
export FOLDS=${FOLDS:-}
[ -z "$FOLDS" ] && unset FOLDS
mkdir -p runs
OUT=runs/retrain_s2.log
log() { echo "=== $(date +%H:%M:%S) $*" | tee -a "$OUT"; }
has() { case " $STEPS " in *" $1 "*) return 0;; esac; return 1; }
log "start: code $(git rev-parse --short HEAD 2>/dev/null)$(git status --porcelain --untracked-files=no 2>/dev/null | grep -q . && echo ' (local changes)'), steps $STEPS"

if has 1; then
  log "1/4 check of the fix on $FROZEN: DT-CATGARD, $CHECK_SEEDS seeds -> runs/fixcheck"
  dtcg train --config "$CONFIG" --seeds "$CHECK_SEEDS" --set "data.dataset=$FROZEN" paths.runs_dir=runs/fixcheck \
      paths.results_dir=results/fixcheck $EXTRA > runs/retrain_s2_fixcheck.log 2>&1
  grep -h "test macro-F1" runs/retrain_s2_fixcheck.log | tee -a "$OUT"
  if ! grep -q "test macro-F1" runs/retrain_s2_fixcheck.log; then
    log "!!! training failed -- stopping; see runs/retrain_s2_fixcheck.log"; exit 1
  fi
  if grep -q "!!" runs/retrain_s2_fixcheck.log; then
    grep -h "!!" runs/retrain_s2_fixcheck.log | head -3 | tee -a "$OUT"
    log "!!! batches still skipped after the fix -- stopping; send runs/retrain_s2_fixcheck.log"; exit 1
  fi
fi

if has 2; then
  log "2/4 leave-one-run-out of the fixed DT-CATGARD on $FROZEN -> results/loro_fix"
  DATASET=$FROZEN ROOT=loro_fix STEPS=train CONFIG=$CONFIG EXTRA_SET="$EXTRA" \
      bash stand/scripts/loro.sh > runs/retrain_s2_loro_fix.log 2>&1
  grep -h "^| DT-CATGARD" "results/loro_fix/$FROZEN/summary.md" 2>/dev/null | tee -a "$OUT"
  grep -h "!!" runs/retrain_s2_loro_fix.log | head -3 | tee -a "$OUT"
fi

if has 3; then
  log "3/4 $ALL: DT-CATGARD and baselines ($SEEDS seeds), ablation, report, figures"
  CONFIG=$CONFIG SERIES=$SERIES DATASET=$ALL SEEDS=$SEEDS EXTRA_SET="$EXTRA" \
      STEPS="train baselines ablation report figures" bash stand/scripts/after_series.sh > runs/retrain_s2_all.log 2>&1
  grep -h "test macro-F1\|!!" runs/retrain_s2_all.log | head -20 | tee -a "$OUT"
  log "3/4 $ALL: split check (random forest, split by time vs random split)"
  "$PY" stand/scripts/split_check.py --config "$CONFIG" --set "data.dataset=$ALL" > runs/retrain_s2_split_check.log 2>&1
  tail -n 5 runs/retrain_s2_split_check.log | tee -a "$OUT"
fi

if has 4; then
  log "4/4 leave-one-run-out on $ALL"
  DATASET=$ALL CONFIG=$CONFIG EXTRA_SET="$EXTRA" bash stand/scripts/loro.sh > runs/retrain_s2_loro_all.log 2>&1
  grep -h "^| " "results/loro/$ALL/summary.md" 2>/dev/null | head -12 | tee -a "$OUT"
fi
log "done: results/fixcheck, results/loro_fix/$FROZEN/summary.md, results/$ALL/tables.md, results/$ALL/split_check.md, results/loro/$ALL/summary.md"
