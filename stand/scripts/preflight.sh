#!/usr/bin/env bash
# Checks that this machine is ready for the testbed, before the first run. Run from the
# repository root as root, with the same variables as run_stand.sh:
#
#   sudo DTCG_PYTHON=$PWD/.venv/bin/python DTCG_RYU=$HOME/ryu-venv/bin/ryu-manager stand/scripts/preflight.sh
#
# Every line is [ OK ], [WARN] (works, but see the hint) or [FAIL] (fix before running).
# Exit code 1 if anything failed.
set -u
PY=${DTCG_PYTHON:-python3}
RYU=${DTCG_RYU:-${SUDO_USER:+/home/$SUDO_USER}/ryu-venv/bin/ryu-manager}
cd "$(dirname "$0")/../.." || exit 1
FAILS=0
ok()   { printf '[ OK ] %s\n' "$1"; }
warn() { printf '[WARN] %s\n       -> %s\n' "$1" "$2"; }
fail() { printf '[FAIL] %s\n       -> %s\n' "$1" "$2"; FAILS=$((FAILS + 1)); }

if [ "$(id -u)" != "0" ]; then
  echo "run as root: sudo DTCG_PYTHON=\$PWD/.venv/bin/python DTCG_RYU=\$HOME/ryu-venv/bin/ryu-manager $0"; exit 1
fi

# --- machine
. /etc/os-release 2>/dev/null && ok "OS: ${PRETTY_NAME:-unknown}, kernel $(uname -r)"
N=$(nproc)
CPU=$(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2- | sed 's/^ //')
if [ "$N" -ge 8 ]; then ok "CPU: $CPU, $N threads"
else warn "CPU: $CPU, only $N threads" "the controller, the collector and the switches need cores of their own; check the trial run"; fi
MEM=$(free -g | awk '/^Mem:/ {print $2}')
if [ "$MEM" -ge 15 ]; then ok "memory: $MEM GiB"; else warn "memory: $MEM GiB" "16 GiB or more is safer"; fi
DISK=$(df -BG --output=avail . | tail -1 | tr -dc 0-9)
if [ "$DISK" -ge 10 ]; then ok "free disk here: $DISK GiB"; else warn "free disk here: $DISK GiB" "a 20-minute run takes up to 0.3 GB, the data sets and models more"; fi
GOV=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo "n/a")
if [ "$GOV" = "performance" ] || [ "$GOV" = "n/a" ]; then ok "CPU governor: $GOV"
else warn "CPU governor: $GOV" "echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor (faster controller)"; fi

# --- Open vSwitch, Mininet, kernel modules, tools
if ovs-vsctl show >/dev/null 2>&1; then ok "Open vSwitch: $(ovs-vsctl --version | head -1)"
else fail "Open vSwitch is not running" "sudo systemctl enable --now openvswitch-switch"; fi
if lsmod 2>/dev/null | grep -q "^openvswitch" || modprobe openvswitch 2>/dev/null; then ok "kernel module openvswitch (datapath kernel)"
else warn "kernel module openvswitch is not available" "add --datapath user to run_stand.sh / run_series.sh (slower)"; fi
if lsmod 2>/dev/null | grep -q "^sch_netem" || modprobe sch_netem 2>/dev/null; then ok "kernel module sch_netem (link delays)"
else warn "kernel module sch_netem is not available" "sudo apt install linux-modules-extra-\$(uname -r), or add --no-link-delay"; fi
if command -v mn >/dev/null; then ok "Mininet: $(mn --version 2>&1 | tail -1)"; else fail "Mininet not found" "sudo apt install mininet"; fi
for t in hping3 iperf3 tc ovs-ofctl curl; do
  if command -v "$t" >/dev/null; then ok "$t: $(command -v "$t")"; else fail "$t not found" "sudo apt install hping3 iperf3 iproute2 openvswitch-switch curl"; fi
done
if /usr/bin/python3 -c "import scapy.all" 2>/dev/null; then ok "scapy for the system python3 (control-plane flood)"
else fail "system python3 cannot import scapy" "sudo apt install python3-scapy"; fi

# --- Python environment of the code
if "$PY" -c "import dt_catgard, mininet, numpy, torch" 2>/dev/null; then
  ok "$PY: dt_catgard, mininet, numpy, torch $("$PY" -c 'import torch; print(torch.__version__)')"
  if "$PY" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
    ok "GPU: $("$PY" -c 'import torch; print(torch.cuda.get_device_name(0))')"
  else
    warn "torch sees no GPU (training would run on the CPU)" "nvidia-smi; a torch build for the CUDA version of the driver (ЗАПУСК.md, section 4)"
  fi
else
  fail "$PY cannot import dt_catgard / mininet / numpy / torch" "python3 -m venv --system-site-packages .venv && .venv/bin/pip install -e '.[dev,stand]'; pass DTCG_PYTHON=\$PWD/.venv/bin/python"
fi

# --- Ryu
if [ -x "$RYU" ]; then
  V=$("$RYU" --version 2>&1 | tail -1)
  case "$V" in
    *4.34*) ok "Ryu: $V ($RYU)";;
    *) fail "Ryu: unexpected version '$V'" "rebuild ~/ryu-venv (ЗАПУСК.md, section 3)";;
  esac
  RPY=$(dirname "$RYU")/python
  EV=$("$RPY" -c "import eventlet; print(eventlet.__version__)" 2>/dev/null || echo "?")
  if [ "$EV" = "0.30.2" ]; then ok "eventlet $EV in the Ryu venv"; else warn "eventlet $EV in the Ryu venv" "Ryu 4.34 is known to work with eventlet 0.30.2 and dnspython<2"; fi
else
  fail "ryu-manager not found at $RYU" "build ~/ryu-venv (ЗАПУСК.md, section 3) and pass DTCG_RYU=\$HOME/ryu-venv/bin/ryu-manager"
fi

# --- leftovers of earlier runs
BUSY=$(ss -ltnup 2>/dev/null | grep -E ':(6653|8080|9500)\b' || true)
if [ -z "$BUSY" ]; then ok "ports 6653 (OpenFlow), 8080 (REST), 9500 (telemetry) are free"
else fail "ports in use:"$'\n'"$BUSY" "an earlier run is still alive: sudo pkill -f ryu-manager; sudo pkill -f dt_catgard.collector"; fi
OLD=$(ovs-vsctl list-br 2>/dev/null | grep -E '^s[0-9]+$' | tr '\n' ' ')
if [ -z "$OLD" ]; then ok "no bridges left from earlier runs"
else warn "bridges left from an earlier run: $OLD" "removed automatically at the start of a run (or: sudo mn -c when nothing runs)"; fi

echo
if [ "$FAILS" -gt 0 ]; then echo "$FAILS problem(s) to fix before the testbed can run"; exit 1; fi
echo "ready: next step is the trial run (ЗАПУСК.md, section 6)"
