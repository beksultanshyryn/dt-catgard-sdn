#!/usr/bin/env bash
# One testbed run on ONE machine: collector + Ryu app + Mininet scenario, then a check of
# the recording and its data set. Run from the repository root as root:
#
#   sudo -E stand/scripts/run_stand.sh --name r01 --seed 1 --duration 1200
#
# Files: runs/stand/<name>/{scenario.jsonl, run.jsonl, snapshots.jsonl.gz, *.log, check.json, run_info.txt}
#        data/stand_runs/<name>/ (data set of this run, if it was not discarded)
#
# Options (defaults in brackets):
#   --name NAME          run directory name [r01]
#   --seed N             seed of traffic and attacks [1]
#   --duration S         run length in seconds, warm-up included [1200]
#   --topology T         fig3_1 | scaled [fig3_1]; for scaled also --switches N --hosts M
#   --datapath D         kernel | user [kernel]; user = OVS without the kernel module (VM, container)
#   --no-link-delay      links without netem delay (when the sch_netem module is missing)
#   --timestamp M        grid | measured [grid]; grid = nominal tick end (one machine, one clock)
#   --no-raw             do not record the raw Ryu snapshots (snapshots.jsonl.gz, ~0.3 GB per 20 min)
#   --flow-every K       flow table of each switch every K-th tick, switches in turn [3]
#                        (= DTCG_FLOW_POLL_EVERY; K <= 3 keeps flow features continuous: the twin
#                        holds a value for 2 ticks; K = 1 = every table every tick, needs a fast CPU)
#   -- ARGS              everything after -- is passed to run_scenario.py (e.g. -- --flows-per-s 40)
# Environment: DTCG_PYTHON (python with dt_catgard and mininet) [python3],
#              DTCG_RYU (ryu-manager of the Ryu venv) [$HOME/ryu-venv/bin/ryu-manager],
#              DTCG_OVS_TRUTH (1 = also read the switches with ovs-ofctl during the run,
#              stand/scripts/ovs_truth.py -> ovs_truth.jsonl.gz; other value = its options) [off],
#              DTCG_RESPOND (1 = respond to every attack episode during the run: stand/scripts/responder.py
#              gets a copy of the snapshots, installs policies through the REST API and logs the twin's
#              prediction -> responses.jsonl; other value = its options, e.g. "--methods nsga2,greedy,none")
#              [off],
#              DTCG_CLOSED_LOOP (1 = Algorithm 1 in the loop: stand/scripts/closed_loop.py gets the collector's
#              telemetry (UDP 9502) and a copy of the snapshots (UDP 9501), decides with the trained ensemble
#              (DTCG_MODELS_ROOT [/home/$SUDO_USER/DT-CATGARD/runs/stand_v2_fig3_1]) and installs policies through
#              the REST API -> closed_loop.jsonl, closed_loop_decisions.csv.gz; other value = its options, e.g.
#              "--dry-run" for the control arm; not together with DTCG_RESPOND) [off],
#              DTCG_FLOW_WORKERS (worker processes of the collector for the flow tables; 0 = in its
#              loop) [4],
#              other DTCG_* variables of the Ryu app (stand/ryu_app/dtcg_ryu.py, e.g. DTCG_FLOW_WIRE,
#              DTCG_MODEL_PATHS, DTCG_WIRE_COMPRESS, DTCG_GC, DTCG_FLOW_CACHE) are passed on.
set -uo pipefail

NAME=r01; SEED=1; DURATION=1200; TOPOLOGY=fig3_1; SWITCHES=""; HOSTS=""
DATAPATH=kernel; LINK_DELAY=1; TIMESTAMP=grid; RAW=1; FLOW_EVERY=${DTCG_FLOW_POLL_EVERY:-3}; PASS=()
PY=${DTCG_PYTHON:-python3}
RYU=${DTCG_RYU:-${SUDO_USER:+/home/$SUDO_USER}/ryu-venv/bin/ryu-manager}
[ -x "$RYU" ] || RYU=$HOME/ryu-venv/bin/ryu-manager

while [ $# -gt 0 ]; do
  case "$1" in
    --name) NAME=$2; shift 2;;
    --seed) SEED=$2; shift 2;;
    --duration) DURATION=$2; shift 2;;
    --topology) TOPOLOGY=$2; shift 2;;
    --switches) SWITCHES=$2; shift 2;;
    --hosts) HOSTS=$2; shift 2;;
    --datapath) DATAPATH=$2; shift 2;;
    --no-link-delay) LINK_DELAY=0; shift;;
    --timestamp) TIMESTAMP=$2; shift 2;;
    --flow-every) FLOW_EVERY=$2; shift 2;;
    --no-raw) RAW=0; shift;;
    -h|--help) sed -n 2,28p "$0"; exit 0;;
    --) shift; PASS=("$@"); break;;
    *) echo "unknown option $1"; exit 2;;
  esac
done

cd "$(dirname "$0")/../.." || exit 1
if [ "$(id -u)" != "0" ]; then echo "run as root: sudo -E $0 ..."; exit 1; fi
if ! ovs-vsctl show >/dev/null 2>&1; then
  echo "Open vSwitch is not running: sudo systemctl start openvswitch-switch"; exit 1
fi
if [ ! -x "$RYU" ]; then echo "ryu-manager not found at $RYU (set DTCG_RYU)"; exit 1; fi
if ! "$PY" -c "import dt_catgard, mininet" 2>/dev/null; then
  echo "$PY cannot import dt_catgard and mininet (set DTCG_PYTHON or pip install -e .)"; exit 1
fi

TOPO_ARGS=(--topology "$TOPOLOGY"); TOPO_NAME=$TOPOLOGY
if [ "$TOPOLOGY" = "scaled" ]; then
  TOPO_ARGS+=(--switches "$SWITCHES" --hosts "$HOSTS"); TOPO_NAME="scaled_${SWITCHES}x${HOSTS}"
fi
RUN=runs/stand/$NAME
INV=runs/stand/inventory_${TOPO_NAME}.json
if [ -e "$RUN/scenario.jsonl" ]; then echo "$RUN already exists; choose another --name"; exit 1; fi
mkdir -p "$RUN"
export PYTHONPATH=$PWD/src${PYTHONPATH:+:$PYTHONPATH}
export DTCG_OVS_DATAPATH=$DATAPATH DTCG_LINK_DELAY=$LINK_DELAY DTCG_FLOW_POLL_EVERY=$FLOW_EVERY
# the Ryu app's defaults, set here so that run_info.txt (line env) records them: flow tables as OpenFlow
# entries, routing along the model's paths, zlib only for a remote collector, tuned cyclic GC (16.10.2026)
export DTCG_FLOW_WIRE=${DTCG_FLOW_WIRE:-binary} DTCG_MODEL_PATHS=${DTCG_MODEL_PATHS:-1} \
       DTCG_WIRE_COMPRESS=${DTCG_WIRE_COMPRESS:-auto} DTCG_GC=${DTCG_GC:-1}
# the collector's worker processes for the flow tables (collector/flowpool.py; 0 = in its loop)
export DTCG_FLOW_WORKERS=${DTCG_FLOW_WORKERS:-4}

# what the run was made on and with (for the report; nothing here changes the run)
{
  echo "date: $(date -Iseconds)"
  G="git -c safe.directory=*"
  echo "commit: $($G rev-parse --short HEAD 2>/dev/null || echo unknown)$($G status --porcelain --untracked-files=no 2>/dev/null | grep -q . && echo ' (+local changes)')"
  echo "options: --name $NAME --seed $SEED --duration $DURATION --topology $TOPO_NAME --datapath $DATAPATH" \
       "--timestamp $TIMESTAMP --flow-every $FLOW_EVERY $([ "$LINK_DELAY" = 0 ] && echo --no-link-delay)" \
       "$([ "$RAW" = 0 ] && echo --no-raw)" \
       "${PASS[@]+-- ${PASS[*]}}"
  echo "env: $(env | grep '^DTCG_' | sort | tr '\n' ' ')"
  echo "kernel: $(uname -r)"
  echo "cpu: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2- | sed 's/^ //'), $(nproc) threads"
  echo "memory: $(free -g | awk '/^Mem:/ {print $2 " GiB"}')"
  echo "ovs: $(ovs-vsctl --version | head -1)"
  echo "ryu: $("$RYU" --version 2>&1 | head -1 || echo unknown)"
  echo "python: $("$PY" --version 2>&1)"
  command -v nvidia-smi >/dev/null && echo "gpu: $(nvidia-smi -L 2>/dev/null | head -1)"
  # other work on the machine when the run starts (the stand itself is not running yet)
  echo "load at start: $(cut -d' ' -f1-3 /proc/loadavg) (1/5/15 min)"
  command -v nvidia-smi >/dev/null && echo "gpu use at start: $(nvidia-smi --query-gpu=utilization.gpu,memory.used \
      --format=csv,noheader 2>/dev/null | head -1)"
  echo "busiest processes at start (%cpu, command):"
  ps -eo pcpu=,args= --sort=-pcpu 2>/dev/null | head -5 | cut -c1-150 | sed 's/^/  /'
} > "$RUN/run_info.txt"

echo "[1/5] inventory -> $INV"
"$PY" stand/mininet/topo.py "${TOPO_ARGS[@]}" --export-inventory "$INV" || exit 1

CLOSED=0; FWD_ARGS=()
if [ -n "${DTCG_CLOSED_LOOP:-}" ] && [ "$DTCG_CLOSED_LOOP" != "0" ]; then
  if [ -n "${DTCG_RESPOND:-}" ] && [ "$DTCG_RESPOND" != "0" ]; then
    echo "DTCG_CLOSED_LOOP and DTCG_RESPOND exclude each other"; exit 1
  fi
  CLOSED=1; FWD_ARGS=(--forward 127.0.0.1:9502); export DTCG_MIRROR=127.0.0.1:9501
fi
echo "[2/5] collector (UDP 127.0.0.1:9500) -> $RUN/run.jsonl"
RAW_ARGS=(); [ "$RAW" = "1" ] && RAW_ARGS=(--raw "$RUN/snapshots.jsonl.gz")
"$PY" -m dt_catgard.collector.service --listen 127.0.0.1:9500 "${TOPO_ARGS[@]}" --out "$RUN/run.jsonl" \
  ${RAW_ARGS[@]+"${RAW_ARGS[@]}"} ${FWD_ARGS[@]+"${FWD_ARGS[@]}"} --scenario "$RUN/scenario.jsonl" --timestamp "$TIMESTAMP" \
  > "$RUN/collector.log" 2>&1 &
COL=$!

RESPOND=0
if [ -n "${DTCG_RESPOND:-}" ] && [ "$DTCG_RESPOND" != "0" ]; then RESPOND=1; export DTCG_MIRROR=127.0.0.1:9501; fi
echo "[3/5] Ryu app (OpenFlow 6653, REST 8080) -> $RUN/ryu.log"
DTCG_INVENTORY=$INV DTCG_COLLECTOR=127.0.0.1:9500 "$RYU" --observe-links --ofp-tcp-listen-port 6653 \
  --wsapi-port 8080 stand/ryu_app/dtcg_ryu.py > "$RUN/ryu.log" 2>&1 &
RYUPID=$!

TRUTH=""; RESP=""; CLP=""
stop_all() {
  # the closed loop first: it removes its policy versions while Ryu still runs
  [ -n "$CLP" ] && kill "$CLP" 2>/dev/null && wait "$CLP" 2>/dev/null
  kill "$RYUPID" 2>/dev/null; kill "$COL" 2>/dev/null
  [ -n "$TRUTH" ] && kill "$TRUTH" 2>/dev/null
  [ -n "$RESP" ] && kill "$RESP" 2>/dev/null
  wait "$RYUPID" 2>/dev/null; wait "$COL" 2>/dev/null
  [ -n "$TRUTH" ] && wait "$TRUTH" 2>/dev/null
  [ -n "$RESP" ] && wait "$RESP" 2>/dev/null
}
trap stop_all EXIT
for _ in $(seq 1 30); do
  curl -s -m 1 http://127.0.0.1:8080/dtcg/state >/dev/null 2>&1 && break
  sleep 1
done
if ! curl -s -m 2 http://127.0.0.1:8080/dtcg/state >/dev/null 2>&1; then
  echo "Ryu REST API did not come up; see $RUN/ryu.log"; exit 1
fi

if [ -n "${DTCG_OVS_TRUTH:-}" ] && [ "$DTCG_OVS_TRUTH" != "0" ]; then
  # independent reading of the switches (ovs-ofctl) for the comparison with the twin; DTCG_OVS_TRUTH=1:
  # defaults of ovs_truth.py, anything else: its options (e.g. "--ports-every 2 --flows-every 10")
  T_ARGS=(); [ "$DTCG_OVS_TRUTH" != "1" ] && read -r -a T_ARGS <<< "$DTCG_OVS_TRUTH"
  echo "      ovs-ofctl reading of the switches -> $RUN/ovs_truth.jsonl.gz"
  "$PY" stand/scripts/ovs_truth.py --inventory "$INV" --out "$RUN/ovs_truth.jsonl.gz" ${T_ARGS[@]+"${T_ARGS[@]}"} \
    > "$RUN/ovs_truth.log" 2>&1 &
  TRUTH=$!
fi

if [ "$RESPOND" = "1" ]; then
  # response to every attack episode (prediction of the twin vs. the network after the policy)
  R_ARGS=(); [ "$DTCG_RESPOND" != "1" ] && read -r -a R_ARGS <<< "$DTCG_RESPOND"
  echo "      responder (snapshots on UDP 127.0.0.1:9501) -> $RUN/responses.jsonl"
  "$PY" stand/scripts/responder.py --listen 127.0.0.1:9501 --scenario "$RUN/scenario.jsonl" --topology "$TOPO_NAME" \
    --out "$RUN/responses.jsonl" ${R_ARGS[@]+"${R_ARGS[@]}"} > "$RUN/responder.log" 2>&1 &
  RESP=$!
fi

if [ "$CLOSED" = "1" ]; then
  # Algorithm 1 in the loop (experiment 7): the detector decides, the policy is installed and released
  C_ARGS=(); [ "$DTCG_CLOSED_LOOP" != "1" ] && read -r -a C_ARGS <<< "$DTCG_CLOSED_LOOP"
  MODELS=${DTCG_MODELS_ROOT:-/home/${SUDO_USER:-$USER}/DT-CATGARD/runs/stand_v2_fig3_1}
  echo "      closed loop (telemetry UDP 9502, snapshots UDP 9501, models $MODELS) -> $RUN/closed_loop.jsonl"
  "$PY" stand/scripts/closed_loop.py --snapshots 127.0.0.1:9501 --telemetry 127.0.0.1:9502 \
    --scenario "$RUN/scenario.jsonl" --topology "$TOPO_NAME" --models-root "$MODELS" \
    --out "$RUN/closed_loop.jsonl" --decisions "$RUN/closed_loop_decisions.csv.gz" ${C_ARGS[@]+"${C_ARGS[@]}"} \
    > "$RUN/closed_loop.log" 2>&1 &
  CLP=$!
fi

echo "[4/5] scenario: $TOPO_NAME, ${DURATION} s, seed $SEED (datapath $DATAPATH)"
EXTRA=(--datapath "$DATAPATH")
[ "$LINK_DELAY" = "0" ] && EXTRA+=(--no-link-delay)
"$PY" -u stand/mininet/run_scenario.py "${TOPO_ARGS[@]}" --duration "$DURATION" --seed "$SEED" \
  --log "$RUN/scenario.jsonl" --inventory "$INV" --telemetry "$RUN/run.jsonl" "${EXTRA[@]}" ${PASS[@]+"${PASS[@]}"} \
  2>&1 | tee "$RUN/scenario.log"
RC=${PIPESTATUS[0]}
sleep 2
stop_all
trap - EXIT

echo "[5/5] check of the recording"
"$PY" -m dt_catgard.cli check-run --config configs/stand.yaml --telemetry "$RUN/run.jsonl" --scenario "$RUN/scenario.jsonl" \
  --topology "$TOPO_NAME" --out "$RUN/check.json" | tee "$RUN/check.txt"
if [ "$RC" = "0" ]; then
  "$PY" -m dt_catgard.cli build-dataset --config configs/stand.yaml --telemetry "$RUN/run.jsonl" --scenario "$RUN/scenario.jsonl" \
    --topology "$TOPO_NAME" --out "data/stand_runs/$NAME"
else
  echo "scenario exit code $RC (3 = discarded); no data set built"
fi
chown -R "${SUDO_USER:-root}" runs data 2>/dev/null || true
exit "$RC"
