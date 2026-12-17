#!/usr/bin/env bash
# Real-time freshness of the twin with the previous and the current collector on the same raw
# recordings. Every run of the given series is replayed twice reproducing the live timing (a
# snapshot reaches the collector when the Ryu app sent it and waits while the collector is busy; the
# processing times are measured during the replay on this machine): once with the collector of
# commit $OLD (before the speed-up), once with the current one. stand/scripts/collector_timing.py
# then compares, per class, how often Freshness would have been below the limit: live recording,
# both replays, and the Ryu app alone (ideal replay run_replay.jsonl). The features of every
# message are the same with both collectors (the speed-up does not change a value); only when the
# messages are ready differs. Run from the repository root with the venv active, as the normal user,
# with no series, training or other replay running (the processing times are measured):
#
#   bash stand/scripts/collector_timing.sh runs/stand/s2
#
# Environment (defaults in brackets): OLD [2ba6dcb] (commit of the previous collector), JOBS [4]
# (runs replayed at a time; old and new with the same number), VARIANTS ["old new"], TOPO [from the
# scenario log, else fig3_1], OUT [results/collector_timing_<series>.md], CPUS [unset; e.g. 0-7,16-23:
# taskset for every replay], FLOW_WORKERS [4: as the live collector of run_stand.sh; worker processes of
# the current collector for the flow tables, collector/flowpool.py].
# Writes next to each run: run_timed_old.jsonl, run_timed_new.jsonl, timing_new.jsonl, timed_*.log.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
[ $# -ge 1 ] || { echo "usage: bash stand/scripts/collector_timing.sh runs/stand/<series> [...]"; exit 1; }
command -v dtcg >/dev/null || { echo "activate the venv first: source .venv/bin/activate"; exit 1; }
OLD=${OLD:-2ba6dcb}; JOBS=${JOBS:-4}; VARIANTS=${VARIANTS:-old new}; CPUS=${CPUS:-}
export PY=${DTCG_PYTHON:-python} CPUS
OUT=${OUT:-results/collector_timing_$(basename "${1%/}").md}

TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
if [[ " $VARIANTS " == *" old "* ]]; then
  mkdir -p "$TMP/old"
  git archive "$OLD" src | tar -x -C "$TMP/old" || { echo "cannot extract commit $OLD"; exit 1; }
  echo "previous collector: commit $OLD -> $("$PY" -c 'import sys; sys.path.insert(0, sys.argv[1]); import dt_catgard; print(dt_catgard.__file__)' "$TMP/old/src")"
fi
export OLD_SRC="$TMP/old/src"
echo "current collector: $(git rev-parse --short HEAD), JSON parser $("$PY" -c 'from dt_catgard.collector.snapshot import json_parser; print(json_parser())')"

topo_of() {
  "$PY" - "$1" <<'EOF'
import json, sys
t = None
for line in open(sys.argv[1] + "/scenario.jsonl"):
    e = json.loads(line)
    if e.get("event") == "run_start" and e.get("topology"):
        t = e["topology"]; break
print(t or "fig3_1")
EOF
}
export -f topo_of

timed_one() {
  v=$1; r=${2%/}
  if [ ! -f "$r/snapshots.jsonl.gz" ] || [ ! -f "$r/scenario.jsonl" ]; then
    echo "$(basename "$r"): skipped (no raw recording)"; return 0
  fi
  topo=${TOPO:-$(topo_of "$r")}
  pin=(); [ -n "$CPUS" ] && pin=(taskset -c "$CPUS")
  t0=$(date +%s)
  if [ "$v" = old ]; then
    PYTHONPATH="$OLD_SRC" ${pin[@]+"${pin[@]}"} "$PY" -m dt_catgard.collector.service --replay "$r/snapshots.jsonl.gz" \
      --out "$r/run_timed_old.jsonl" --scenario "$r/scenario.jsonl" --topology "$topo" --timestamp grid \
      > "$r/timed_old.log" 2>&1
  else
    ${pin[@]+"${pin[@]}"} "$PY" -m dt_catgard.collector.service --replay "$r/snapshots.jsonl.gz" \
      --out "$r/run_timed_new.jsonl" --scenario "$r/scenario.jsonl" --topology "$topo" --timestamp grid \
      --timing-log "$r/timing_new.jsonl" --flow-workers "${FLOW_WORKERS:-4}" > "$r/timed_new.log" 2>&1
  fi
  echo "$(basename "$r"): $v $(tail -1 "$r/timed_$v.log") ($(( $(date +%s) - t0 )) s)"
}
export -f timed_one

for v in $VARIANTS; do
  echo "=== $(date +%H:%M:%S) $v collector, replay with the live timing ($JOBS at a time)"
  for d in "$@"; do
    if [ -f "$d/scenario.jsonl" ]; then echo "$d"; else ls -d "${d%/}"/*/ 2>/dev/null; fi
  done | xargs -P "$JOBS" -I{} bash -c 'timed_one "$1" "$2"' _ "$v" {}
done
echo "=== $(date +%H:%M:%S) report -> $OUT"
"$PY" stand/scripts/collector_timing.py "$@" --out "$OUT"
