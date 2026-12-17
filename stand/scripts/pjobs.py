"""Run shell commands N at a time (training seeds, folds and ablation variants share the GPU: one model
uses a small part of it). Each command's output goes to its own log; the summary says how long each took
and which failed. Exit code 1 if any command failed.

    python stand/scripts/pjobs.py --jobs 3 --logs runs/logs/train_s2 -- "dtcg train ... --seed-start 0 --seeds 1" ...
    python stand/scripts/pjobs.py --jobs 3 --logs runs/logs/loro --file commands.txt   # one command per line

A command line that starts with "SERIAL " runs alone (after the parallel ones before it have finished and
before any after it start): e.g. the random forest, which uses every CPU core by itself.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time


def run(commands, jobs, logs, env=None):
    os.makedirs(logs, exist_ok=True)
    groups, cur = [], []
    for c in commands:
        if c.startswith("SERIAL "):
            if cur:
                groups.append((False, cur))
                cur = []
            groups.append((True, [c[len("SERIAL "):]]))
        else:
            cur.append(c)
    if cur:
        groups.append((False, cur))
    results, k = [], 0
    for serial, group in groups:
        pending = list(group)
        running = []
        width = 1 if serial else max(1, jobs)
        while pending or running:
            while pending and len(running) < width:
                cmd = pending.pop(0)
                k += 1
                log = os.path.join(logs, "job_%03d.log" % k)
                fh = open(log, "w")
                fh.write("$ %s\n" % cmd)
                fh.flush()
                p = subprocess.Popen(cmd, shell=True, stdout=fh, stderr=subprocess.STDOUT, env=env)
                running.append((p, cmd, log, fh, time.time()))
                print("%s start  [%d] %s" % (time.strftime("%H:%M:%S"), k, cmd), flush=True)
            time.sleep(1.0)
            still = []
            for p, cmd, log, fh, t0 in running:
                if p.poll() is None:
                    still.append((p, cmd, log, fh, t0))
                    continue
                fh.close()
                dt = time.time() - t0
                results.append((cmd, p.returncode, dt, log))
                print("%s %s %5.0f s  %s  (log %s)" % (time.strftime("%H:%M:%S"), "done " if p.returncode == 0
                                                       else "FAIL ", dt, cmd, log), flush=True)
            running = still
    failed = [r for r in results if r[1] != 0]
    print("%d commands, %d failed" % (len(results), len(failed)), flush=True)
    for cmd, rc, dt, log in failed:
        print("  FAILED (exit %d): %s -- see %s" % (rc, cmd, log), flush=True)
    return 1 if failed else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--jobs", type=int, default=int(os.environ.get("GPU_JOBS", "3")))
    ap.add_argument("--logs", required=True, help="directory for one log per command")
    ap.add_argument("--file", default=None, help="commands, one per line (# comments allowed)")
    ap.add_argument("commands", nargs="*")
    args = ap.parse_args(argv)
    cmds = [c for c in args.commands if c != "--"]
    if args.file:
        with open(args.file) as fh:
            cmds += [l.strip() for l in fh if l.strip() and not l.strip().startswith("#")]
    if not cmds:
        print("no commands")
        return 1
    return run(cmds, args.jobs, args.logs)


if __name__ == "__main__":
    sys.exit(main())
