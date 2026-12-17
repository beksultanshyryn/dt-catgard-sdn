"""Independent reading of the switches during a testbed run, for the comparison of the digital twin
with the switches themselves: `ovs-ofctl dump-ports` and `dump-flows` on the 100 ms grid of the Ryu
app, raw text with the wall-clock time of every call.

Started by run_stand.sh when DTCG_OVS_TRUTH is set (as root, like ovs-ofctl needs); by hand:

    sudo python3 stand/scripts/ovs_truth.py --inventory runs/stand/inventory_fig3_1.json \
        --out runs/stand/test/ovs_truth.jsonl.gz [--ports-every 1] [--flows-every 10]

At every --ports-every-th grid point k (time k * 0.1 s, as the Ryu app's rounds) all switches are
asked for their port counters at once (one ovs-ofctl per switch, in parallel); at every
--flows-every-th grid point also for their flow tables. Output (gzip, JSON lines): a header
{"format": "dtcg-ovs-truth-1", ...}, then one line per call
{"k", "t_grid", "sw", "what": "ports" | "flows", "t0", "t1", "rc", "text"} with t0 / t1 the wall
clock right before starting and right after the end of that ovs-ofctl. Nothing is parsed here
(stand/scripts/twin_vs_ovs.py does that), so a parsing question never needs a new recording.
A grid point missed by more than one tick (machine busy) is skipped and counted. Stops at SIGTERM /
SIGINT or after --duration seconds.

ASSUMPTION: the reading adds load (an ovs-ofctl process per switch and request; with a full flow
table dump-flows costs the switch about as much as one flow-statistics request of the Ryu app);
the defaults keep it to one dump-flows per switch and second. The run records that it was on
(run_info.txt, DTCG_OVS_TRUTH).
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import signal
import subprocess
import sys
import time

STOP = False


def _stop(*_):
    global STOP
    STOP = True


def switches_of(inventory: str):
    with open(inventory) as fh:
        inv = json.load(fh)
    return sorted(inv["switches"], key=lambda n: (len(n), n))


def run_calls(cmds, timeout):
    """Start all commands at once; [(t0, t1, rc, stdout or stderr)] in the same order."""
    procs = []
    for cmd in cmds:
        t0 = time.time()
        try:
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        except OSError as exc:
            procs.append((t0, None, str(exc)))
            continue
        procs.append((t0, p, None))
    out = []
    for t0, p, err in procs:
        if p is None:
            out.append((t0, time.time(), -1, err))
            continue
        try:
            so, se = p.communicate(timeout=timeout)
            rc = p.returncode
        except subprocess.TimeoutExpired:
            p.kill()
            so, se = p.communicate()
            rc = -9
        t1 = time.time()
        text = so.decode("utf-8", "replace") if rc == 0 else (se or so).decode("utf-8", "replace")[:500]
        out.append((t0, t1, rc, text))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--inventory", help="inventory JSON of the run (switch names)")
    ap.add_argument("--switches", help="comma-separated switch names (instead of --inventory)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--poll-ms", type=float, default=100.0, help="grid of the Ryu app, ms")
    ap.add_argument("--ports-every", type=int, default=1, help="dump-ports every k-th grid point")
    ap.add_argument("--flows-every", type=int, default=10, help="dump-flows every k-th grid point (0 = never)")
    ap.add_argument("--duration", type=float, default=0.0, help="stop after this many seconds (0 = at SIGTERM)")
    ap.add_argument("--timeout", type=float, default=2.0, help="seconds an ovs-ofctl may take")
    ap.add_argument("--ofctl", default="ovs-ofctl")
    args = ap.parse_args(argv)
    if args.switches:
        sws = [s for s in args.switches.split(",") if s]
    elif args.inventory:
        sws = switches_of(args.inventory)
    else:
        ap.error("--inventory or --switches")
    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    poll = args.poll_ms / 1000.0
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    try:
        ver = subprocess.run([args.ofctl, "--version"], capture_output=True, text=True, timeout=5).stdout.splitlines()[0]
    except (OSError, subprocess.SubprocessError, IndexError):
        ver = None
    t_start = time.time()
    skipped = calls = failed = 0
    with gzip.open(args.out, "wt", compresslevel=3) as fh:
        fh.write(json.dumps({"format": "dtcg-ovs-truth-1", "switches": sws, "poll_s": poll,
                             "ports_every": args.ports_every, "flows_every": args.flows_every,
                             "ofctl": ver, "t_start": t_start, "pid": os.getpid()}) + "\n")
        k = int(math.ceil(time.time() / poll))
        while not STOP:
            target = k * poll
            delay = target - time.time()
            if delay > 0:
                time.sleep(delay)
            if STOP:
                break
            if time.time() - target > poll:          # missed by more than a tick: skip to the next one
                nk = int(math.floor(time.time() / poll)) + 1
                skipped += nk - k
                k = nk
                continue
            if args.duration and time.time() - t_start > args.duration:
                break
            whats = []
            if args.ports_every > 0 and k % args.ports_every == 0:
                whats.append("ports")
            if args.flows_every > 0 and k % args.flows_every == 0:
                whats.append("flows")
            if whats:
                jobs = [(sw, w) for w in whats for sw in sws]
                cmds = [[args.ofctl, "-O", "OpenFlow13", "dump-ports" if w == "ports" else "dump-flows", sw]
                        for sw, w in jobs]
                for (sw, w), (t0, t1, rc, text) in zip(jobs, run_calls(cmds, args.timeout)):
                    calls += 1
                    failed += rc != 0
                    fh.write(json.dumps({"k": k, "t_grid": round(target, 3), "sw": sw, "what": w, "t0": round(t0, 6),
                                         "t1": round(t1, 6), "rc": rc, "text": text}, separators=(",", ":")) + "\n")
            k += 1
        fh.write(json.dumps({"end": time.time(), "calls": calls, "failed": failed, "skipped_grid_points": skipped}) + "\n")
    print("ovs_truth: %d calls (%d failed), %d grid points skipped, %.0f s" % (calls, failed, skipped,
                                                                             time.time() - t_start), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
