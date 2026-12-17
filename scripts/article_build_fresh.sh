#!/usr/bin/env bash
# Article protocol (docs/article_protocol.md), step 1: build the fresh test sets from the raw recordings of the
# dry and no-response arms of the live series, with the pipeline of the v2 data set (ЗАПУСК.md, series v2:
# CONFIG=configs/stand_offline.yaml, REPLAY_TIMING=ideal, STEPS="replay recheck dataset"). Only data checks follow;
# no model is run here. The recordings stay as they are: every run gets a directory under runs/article/fresh/<set>/
# with a copy of scenario.jsonl and the replayed telemetry and checks; the data sets go to data/article_<set>_fig3_1.
#
#   bash scripts/article_build_fresh.sh            # all three sets; JOBS [4] replays at a time, under nice
#
# Sets: fresh (64 runs, the main test), repeat (v2cl2/dry: the seeds of v2cl recorded again), stress (v3cl3/dry 1101-1108).
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
PY=${DTCG_PYTHON:-.venv/bin/python}
CONFIG=configs/stand_offline.yaml
TOPO=fig3_1
JOBS=${JOBS:-4}
OUT=runs/article/fresh
H=$HOME

declare -A SRC=(
  [fresh]="$H/DT-CATGARD/runs/stand/v2p/none/r50[1-8] $H/DT-CATGARD-cl/runs/stand/v2cl/dry/r60[1-8] \
$H/DT-CATGARD-v3/runs/stand/v3cl/dry/r80[1-8] $H/DT-CATGARD-v3h/runs/stand/v3cl2/dry/r9[01][0-9] \
$H/DT-CATGARD-v3w/runs/stand/v3cl3/dry/r10[0-2][0-9]"
  [repeat]="$H/DT-CATGARD-cl2/runs/stand/v2cl2/dry/r60[1-8]"
  [stress]="$H/DT-CATGARD-v3w/runs/stand/v3cl3/dry/r110[1-8]"
)

prepare_one() {   # $1 source run directory, $2 destination directory
  local src=$1 dst=$2
  mkdir -p "$dst"
  cp "$src/scenario.jsonl" "$dst/scenario.jsonl"
  echo "$src" > "$dst/SOURCE.txt"
  nice -n 10 "$PY" -m dt_catgard.collector.service --replay "$src/snapshots.jsonl.gz" --out "$dst/run_replay.jsonl" \
      --scenario "$src/scenario.jsonl" --topology "$TOPO" --timestamp grid --replay-ideal-collector > "$dst/replay.log" 2>&1
  nice -n 10 "$PY" -m dt_catgard.cli check-run --config "$CONFIG" --telemetry "$dst/run_replay.jsonl" \
      --scenario "$dst/scenario.jsonl" --topology "$TOPO" --out "$dst/check_stand_offline_replay.json" \
      > "$dst/check_stand_offline_replay.txt" 2>&1
  echo "$(basename "$dst"): $(grep -o 'verdict: [A-Z]*' "$dst/check_stand_offline_replay.txt" | tail -1)"
}
export -f prepare_one
export PY CONFIG TOPO

for set in fresh repeat stress; do
  echo "=== $(date +%H:%M:%S) $set: replay and check ($JOBS at a time)"
  for src in ${SRC[$set]}; do
    [ -f "$src/snapshots.jsonl.gz" ] || { echo "skip $src (no raw recording)"; continue; }
    series=$(basename "$(dirname "$(dirname "$src")")"); arm=$(basename "$(dirname "$src")")
    echo "$src $OUT/$set/${series}_${arm}_$(basename "$src")"
  done | xargs -P "$JOBS" -L 1 bash -c 'prepare_one "$0" "$1"'
  echo "=== $(date +%H:%M:%S) $set: data set data/article_${set}_$TOPO"
  nice -n 10 "$PY" -m dt_catgard.cli build-dataset --config "$CONFIG" --runs-dir "$OUT/$set" --topology "$TOPO" \
      --out "data/article_${set}_$TOPO" --telemetry-name run_replay.jsonl --check-name check_stand_offline_replay.json \
      --set "data.dataset=article_${set}_$TOPO" || echo "!!! build-dataset failed for $set"
done
echo "=== $(date +%H:%M:%S) done"
