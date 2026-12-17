#!/usr/bin/env bash
# A series of testbed runs with consecutive seeds, then ONE data set of all usable runs.
# Run from the repository root as root (same environment variables as run_stand.sh):
#
#   sudo -E stand/scripts/run_series.sh --runs 6 --duration 1200
#
# Runs go to runs/stand/<series>/<prefix>01, <prefix>02, ... one after another (seeds
# first-seed, first-seed+1, ...). A discarded run is reported and the series goes on; a run
# directory that already has a scenario log is skipped, so an interrupted series is resumed
# by starting the same command again. At the end the script prints the check verdict of
# every run and builds data/<dataset> from the finished runs whose check is not FAIL.
#
# Options (defaults in brackets):
#   --runs N            number of runs [6]
#   --first-seed S      seed of the first run [1]
#   --series NAME       sub-directory of runs/stand [main]
#   --prefix P          run name prefix [r]
#   --dataset NAME      data set directory under data/ [stand_<topology>; for a series other than
#                       main: stand_<series>_<topology>, so that series do not overwrite each other]
#   --pause S           pause between runs, s [10]
#   anything else (--duration, --topology, --switches, --hosts, --datapath, --no-link-delay,
#   --timestamp, --flow-every, -- scenario args) is passed to run_stand.sh unchanged.
set -uo pipefail

RUNS=6; FIRST=1; SERIES=main; PREFIX=r; DATASET=""; PAUSE=10; TOPO=fig3_1; SW=""; HO=""; FWD=()
PY=${DTCG_PYTHON:-python3}
while [ $# -gt 0 ]; do
  case "$1" in
    --runs) RUNS=$2; shift 2;;
    --first-seed) FIRST=$2; shift 2;;
    --series) SERIES=$2; shift 2;;
    --prefix) PREFIX=$2; shift 2;;
    --dataset) DATASET=$2; shift 2;;
    --pause) PAUSE=$2; shift 2;;
    --topology) TOPO=$2; FWD+=("$1" "$2"); shift 2;;
    --switches) SW=$2; FWD+=("$1" "$2"); shift 2;;
    --hosts) HO=$2; FWD+=("$1" "$2"); shift 2;;
    -h|--help) sed -n 2,25p "$0"; exit 0;;
    --) FWD+=("$@"); break;;
    *) FWD+=("$1"); shift;;
  esac
done
cd "$(dirname "$0")/../.." || exit 1
if [ "$(id -u)" != "0" ]; then echo "run as root: sudo -E $0 ..."; exit 1; fi
TOPO_NAME=$TOPO; [ "$TOPO" = "scaled" ] && TOPO_NAME="scaled_${SW}x${HO}"
if [ "$SERIES" = "main" ]; then DATASET=${DATASET:-stand_${TOPO_NAME}}; else DATASET=${DATASET:-stand_${SERIES}_${TOPO_NAME}}; fi
DIR=runs/stand/$SERIES
mkdir -p "$DIR"
export PYTHONPATH=$PWD/src${PYTHONPATH:+:$PYTHONPATH}

T0=$(date +%s)
for i in $(seq 0 $((RUNS - 1))); do
  SEED=$((FIRST + i))
  NAME=$(printf "%s%02d" "$PREFIX" "$SEED")
  if [ -e "$DIR/$NAME/scenario.jsonl" ]; then
    echo "=== $NAME: already recorded, skipped"
    continue
  fi
  echo "=== $NAME (seed $SEED), run $((i + 1)) of $RUNS, $(date +%H:%M:%S)"
  stand/scripts/run_stand.sh --name "$SERIES/$NAME" --seed "$SEED" ${FWD[@]+"${FWD[@]}"}
  echo "=== $NAME: exit code $? ($(( ($(date +%s) - T0) / 60 )) min since the start of the series)"
  [ "$i" -lt $((RUNS - 1)) ] && sleep "$PAUSE"
done

echo
echo "=== series $DIR"
"$PY" - "$DIR" <<'EOF' | tee "$DIR/series_summary.txt"
import json, os, sys
d = sys.argv[1]
print("%-8s %-8s %-9s %-8s %-10s %s" % ("run", "verdict", "msgs/s", "missing", "discarded", "ticks by class"))
for name in sorted(os.listdir(d)):
    p = os.path.join(d, name)
    if not os.path.isdir(p):
        continue
    chk = os.path.join(p, "check.json")
    ev = [json.loads(l) for l in open(os.path.join(p, "scenario.jsonl"))] if os.path.exists(os.path.join(p, "scenario.jsonl")) else []
    disc = [e.get("reason") for e in ev if e.get("event") == "discard"]
    if not os.path.exists(chk):
        print("%-8s %-8s %-9s %-8s %-10s %s" % (name, "-", "-", "-", "yes" if disc else "-", disc[0] if disc else "no check.json"))
        continue
    c = json.load(open(chk))
    print("%-8s %-8s %-9s %-8s %-10s %s" % (name, c.get("verdict"), c.get("messages_per_s", "-"),
          c.get("twin", {}).get("missing_share", "-"), "yes" if disc else "no", c.get("ticks_by_class", "-")))
EOF
echo
echo "=== data set data/$DATASET from the usable runs of $DIR"
"$PY" -m dt_catgard.cli build-dataset --config configs/stand.yaml --runs-dir "$DIR" --topology "$TOPO_NAME" --out "data/$DATASET"
RC=$?
chown -R "${SUDO_USER:-root}" runs data 2>/dev/null || true
exit $RC
