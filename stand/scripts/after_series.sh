#!/usr/bin/env bash
# After a series of testbed runs: recompute the telemetry of every run from its raw
# recording with the current collector, check it, build one data set and run training,
# baselines, ablation, robustness, report and figures. Run from the repository root with
# the venv activated, as the normal user (no root needed):
#
#   bash stand/scripts/after_series.sh            # series runs/stand/main
#   SERIES=s2 bash stand/scripts/after_series.sh  # series runs/stand/s2 -> data/stand_s2_fig3_1
#
# Replay (collector.service --replay) reproduces the live collector, including its timing:
# a snapshot reaches it when the Ryu app sent it and waits while the collector is busy;
# the processing times are measured during the replay on this machine. The live files of
# the runs (run.jsonl, check.json) stay as they are; the replay writes run_replay.jsonl,
# check_replay.json / .txt and replay.log next to them.
#
# Environment (defaults in brackets): CONFIG [configs/stand.yaml] (configs/stand_offline.yaml:
# offline evaluation, the twin accepts messages up to 2 s late), SERIES [main], TOPO [fig3_1], DATASET [stand_$TOPO for the
# series main, otherwise stand_${SERIES}_$TOPO], SEEDS [3] (train, baselines, robustness),
# STEPS [replay dataset train baselines ablation robustness report figures]: without "replay" the
# data set is built from the live files of the runs (run.jsonl, check.json); "recheck" checks the
# telemetry again with CONFIG (check_<config name>.json, used by the data set); a later call with e.g.
# STEPS="ablation robustness report figures" continues on the data set already built,
# JOBS [8] (runs replayed in parallel), REPLAY_TIMING [1] (1: the replay reproduces the live
# collector with its queue; 0: arrival times recorded live, nothing dropped; ideal: a collector
# without processing time, message at the Ryu app's send time -- for the offline evaluation with
# configs/stand_offline.yaml),
# DEMO [0] (1: afterwards the synthetic demo on the GPU, results/synthetic_fig3_1_demo_gpu),
# GPU_JOBS [3] (train / baselines / ablation: seeds trained at the same time; logs in runs/logs/<data set>/),
# EXTRA_SET (extra --set overrides for every dtcg call, e.g. "train.epochs=1" for a dry run),
# RESPONSE_SEEDS [30] (step response-stand: seeds of every stochastic response method).
# Further STEPS: significance (paired model differences), response-stand (response methods on the twin
# states of the recorded runs), online-stand (algorithm 1 end to end on the runs of the test part, after
# train: results/<data set>/online_stand and online_stand_50ms).
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
SERIES=${1:-${SERIES:-main}}; TOPO=${TOPO:-fig3_1}
if [ "$SERIES" = "main" ]; then DATASET=${DATASET:-stand_$TOPO}; else DATASET=${DATASET:-stand_${SERIES}_$TOPO}; fi
SEEDS=${SEEDS:-3}; JOBS=${JOBS:-8}; DEMO=${DEMO:-0}; EXTRA_SET=${EXTRA_SET:-}; CONFIG=${CONFIG:-configs/stand.yaml}
STEPS=${STEPS:-replay dataset train baselines ablation robustness report figures}
has() { case " $STEPS " in *" $1 "*) return 0;; esac; return 1; }
if has replay; then TEL=run_replay.jsonl; CHK=check_replay.json; else TEL=run.jsonl; CHK=check.json; fi
if has recheck; then CHK=check_$(basename "$CONFIG" .yaml)$(has replay && echo _replay).json; fi
export CONFIG TEL CHK REPLAY_TIMING=${REPLAY_TIMING:-1}
DIR=runs/stand/$SERIES
export PY=${DTCG_PYTHON:-python} TOPO
command -v dtcg >/dev/null || { echo "activate the venv first: source .venv/bin/activate"; exit 1; }
[ -d "$DIR" ] || { echo "no series at $DIR"; exit 1; }

replay_one() {
  r=${1%/}
  if [ ! -f "$r/snapshots.jsonl.gz" ] || [ ! -f "$r/scenario.jsonl" ]; then
    echo "$(basename "$r"): skipped (no raw recording)"; return 0
  fi
  RT=(); [ "${REPLAY_TIMING:-1}" = "0" ] && RT=(--replay-recorded-times)
  [ "${REPLAY_TIMING:-1}" = "ideal" ] && RT=(--replay-ideal-collector)
  "$PY" -m dt_catgard.collector.service --replay "$r/snapshots.jsonl.gz" --out "$r/run_replay.jsonl" \
      --scenario "$r/scenario.jsonl" --topology "$TOPO" --timestamp grid ${RT[@]+"${RT[@]}"} > "$r/replay.log" 2>&1
  "$PY" -m dt_catgard.cli check-run --config "$CONFIG" --telemetry "$r/run_replay.jsonl" \
      --scenario "$r/scenario.jsonl" --topology "$TOPO" --out "$r/check_replay.json" > "$r/check_replay.txt" 2>&1
  echo "$(basename "$r"): replay $(grep -o 'verdict: [A-Z]*' "$r/check_replay.txt" | tail -1)"
}
export -f replay_one

if has replay; then
echo "=== $(date +%H:%M:%S) replay of the raw recordings in $DIR ($JOBS at a time)"
ls -d "$DIR"/*/ | xargs -P "$JOBS" -I{} bash -c 'replay_one "$1"' _ {}

echo "=== $(date +%H:%M:%S) checks of the replayed runs (live check in brackets)"
"$PY" - "$DIR" <<'EOF' | tee "$DIR/series_summary_replay.txt"
import json, os, sys
d = sys.argv[1]
print("%-8s %-14s %-8s %-10s %-9s %s" % ("run", "verdict", "msgs/s", "delay p50", "missing", "ticks by class"))
for name in sorted(os.listdir(d)):
    p = os.path.join(d, name, "check_replay.json")
    if not os.path.exists(p):
        continue
    c = json.load(open(p))
    live = os.path.join(d, name, "check.json")
    lv = json.load(open(live)).get("verdict") if os.path.exists(live) else "-"
    print("%-8s %-14s %-8s %-10s %-9s %s" % (name, "%s (%s)" % (c.get("verdict"), lv), c.get("messages_per_s", "-"),
          c.get("message_delay_ms", {}).get("median", "-"), c.get("twin", {}).get("missing_share", "-"),
          c.get("ticks_by_class", "-")))
EOF
fi

if has recheck; then
  echo "=== $(date +%H:%M:%S) check of $TEL with $CONFIG -> $CHK"
  for r in "$DIR"/*/; do
    r=${r%/}
    [ -f "$r/$TEL" ] && [ -f "$r/scenario.jsonl" ] || continue
    "$PY" -m dt_catgard.cli check-run --config "$CONFIG" --telemetry "$r/$TEL" --scenario "$r/scenario.jsonl" \
        --topology "$TOPO" --out "$r/$CHK" > "$r/${CHK%.json}.txt" 2>&1
    echo "$(basename "$r"): $(grep -o 'verdict: [A-Z]*' "$r/${CHK%.json}.txt" | tail -1)  $(grep -o 'missing_share.: [0-9.]*' "$r/${CHK%.json}.txt" | head -1)"
  done
fi

SET=(--set "data.dataset=$DATASET")
[ -n "$EXTRA_SET" ] && SET+=($EXTRA_SET)
if has dataset; then
echo "=== $(date +%H:%M:%S) data set data/$DATASET (from $TEL, $CHK)"
rm -f "data/$DATASET/BUILT_FROM_FAILED_RUNS.txt"
if ! dtcg build-dataset --config "$CONFIG" --runs-dir "$DIR" --topology "$TOPO" --out "data/$DATASET" \
       --telemetry-name "$TEL" --check-name "$CHK" "${SET[@]}"; then
  # no run passed the check: train on all finished runs anyway, so that there are numbers,
  # and say so loudly (the verdicts are in the series summary)
  echo "!!! no run passed the check; the data set is built from ALL finished runs (--include-failed)"
  echo "!!! the results below come from runs whose check is FAIL -- see the series summary in $DIR"
  dtcg build-dataset --config "$CONFIG" --runs-dir "$DIR" --topology "$TOPO" --out "data/$DATASET" --include-failed \
      --telemetry-name "$TEL" --check-name "$CHK" "${SET[@]}" || exit 1
  echo "built with --include-failed: check verdicts FAIL" > "data/$DATASET/BUILT_FROM_FAILED_RUNS.txt"
fi
fi

for name in $STEPS; do
  case "$name" in
    replay|recheck|dataset) continue;;
    train|baselines|ablation|ablation-removal)
      # one process per seed, GPU_JOBS at a time (each seed writes its own directories)
      n=$SEEDS; [ "$name" = ablation ] && n=1
      CMDS=$(mktemp)
      for sd in $(seq 0 $((n - 1))); do
        echo "dtcg $name --config $CONFIG --seed-start $sd --seeds 1 ${SET[*]}" >> "$CMDS"
      done
      echo "=== $(date +%H:%M:%S) dtcg $name: $n seed(s), ${GPU_JOBS:-3} at a time ($CONFIG, $DATASET)"
      "$PY" stand/scripts/pjobs.py --jobs "${GPU_JOBS:-3}" --logs "runs/logs/$DATASET/$name" --file "$CMDS" \
        || echo "!!! dtcg $name failed (see runs/logs/$DATASET/$name)"
      rm -f "$CMDS"
      continue;;
    robustness) step="$name --seeds $SEEDS";;
    response-stand)
      # response methods on the twin states of the recorded runs (CPU, one process per run, one BLAS thread
      # each: the matrices are small; RESPONSE_SEEDS [30])
      echo "=== $(date +%H:%M:%S) dtcg response-stand ($CONFIG, $DIR)"
      OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
        dtcg response-stand --config "$CONFIG" "${SET[@]}" --runs-dir "$DIR" --seeds "${RESPONSE_SEEDS:-30}" \
        --out "results/$DATASET/response_stand" || echo "!!! dtcg response-stand failed"
      continue;;
    online-stand)
      # algorithm 1 end to end on the runs of the test part (CPU, one process per run): with the deadline of
      # CONFIG, and with the live deadline of 50 ms (online_stand_50ms)
      echo "=== $(date +%H:%M:%S) dtcg online-stand ($CONFIG, $DIR)"
      OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
        dtcg online-stand --config "$CONFIG" "${SET[@]}" --runs-dir "$DIR" \
        --out "results/$DATASET/online_stand" || echo "!!! dtcg online-stand failed"
      OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
        dtcg online-stand --config "$CONFIG" "${SET[@]}" twin.deadline_ms=50 --runs-dir "$DIR" \
        --out "results/$DATASET/online_stand_50ms" || echo "!!! dtcg online-stand (50 ms) failed"
      continue;;
    *) step=$name;;
  esac
  echo "=== $(date +%H:%M:%S) dtcg $step ($CONFIG, $DATASET)"
  dtcg $step --config "$CONFIG" "${SET[@]}" || echo "!!! dtcg $step failed"
done
if [ -f "results/$DATASET/tables.md" ]; then
  echo "=== $(date +%H:%M:%S) stand results: results/$DATASET/tables.md"
else
  echo "=== $(date +%H:%M:%S) data set: data/$DATASET (no results/$DATASET/tables.md: training and report not among STEPS)"
fi

if [ "$DEMO" = "1" ]; then
  DSET=(--set "data.dataset=synthetic_fig3_1_demo_gpu")
  [ -n "$EXTRA_SET" ] && DSET+=($EXTRA_SET)
  for step in "generate" "train" "baselines" "ablation --seeds 1" "robustness" "latency" "response" \
              "online" "report" "figures"; do
    echo "=== $(date +%H:%M:%S) dtcg $step (configs/demo.yaml on the GPU)"
    dtcg $step --config configs/demo.yaml "${DSET[@]}" || echo "!!! dtcg $step failed"
  done
  echo "=== $(date +%H:%M:%S) synthetic demo results: results/synthetic_fig3_1_demo_gpu/tables.md"
fi
echo "=== $(date +%H:%M:%S) done"
