#!/usr/bin/env bash
# Prints the testbed environment (section 3.1 / table of the stand). A missing tool does not abort.
# Usage: bash stand/scripts/check_env.sh [path/to/ryu-venv] > runs/env.txt
RYU_VENV="${1:-${RYU_VENV:-$HOME/ryu-venv}}"

run() {
    echo "### $*"
    if command -v "$1" >/dev/null 2>&1; then
        "$@" 2>&1 || echo "(exit code $?)"
    else
        echo "(not found: $1)"
    fi
    echo
}

run date
run hostnamectl
echo "### lscpu | grep -E 'Model name|^CPU\(s\)'"
if command -v lscpu >/dev/null 2>&1; then lscpu | grep -E 'Model name|^CPU\(s\)' || true; else echo "(not found: lscpu)"; fi
echo
run free -h
run nvidia-smi
run mn --version
run ovs-vsctl --version
if [ -x "$RYU_VENV/bin/ryu-manager" ]; then
    echo "### $RYU_VENV/bin/ryu-manager --version"
    "$RYU_VENV/bin/ryu-manager" --version 2>&1 || echo "(exit code $?)"
    echo
else
    run ryu-manager --version
fi
echo "### python3 -c \"import torch; print(torch.__version__)\""
python3 -c "import torch; print(torch.__version__)" 2>&1 || echo "(torch not available)"
echo
run hping3 --version
run iperf3 --version
echo "### python3 -c \"import scapy; print(scapy.__version__)\""
python3 -c "import scapy; print(scapy.__version__)" 2>&1 || echo "(scapy not available)"
echo
echo "### PTP (linuxptp)"
if command -v pmc >/dev/null 2>&1; then
    pmc -u -b 0 'GET TIME_STATUS_NP' 2>&1 | grep -E 'master_offset|gmPresent' || echo "(ptp4l not running)"
else
    echo "(not found: pmc)"
fi
