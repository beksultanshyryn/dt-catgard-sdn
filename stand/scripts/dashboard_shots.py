#!/usr/bin/env python3
"""Screenshots of the dashboard (stand/scripts/dashboard.py) during a live series, taken by headless Chrome:
one a few seconds after every attack start of the newest run of the series (the attack on the page: red
attackers, the victim, the load of the tick, the twin's state) and one every --every seconds. No root is
needed here; the dashboard itself runs in another terminal (with sudo, for the flow tables):

    sudo .venv/bin/python stand/scripts/dashboard.py --run runs/stand/v2r2          # terminal 2
    .venv/bin/python stand/scripts/dashboard_shots.py --series v2r2                  # terminal 3

Files: <out>/<run>_ep<N>_<class>_<kind>.png and <out>/<run>_t<seconds>.png (default out: ~/screens/<series>).
Stops with Ctrl+C, or on its own when the series' newest run has ended and no new run started in 20 min.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import time

CHROME = next((c for c in ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser")
               if subprocess.run(["which", c], capture_output=True).returncode == 0), None)


def newest_run(series_dir: str):
    runs = [d for d in glob.glob(os.path.join(series_dir, "r*")) if os.path.isdir(d)]
    runs = [d for d in runs if os.path.exists(os.path.join(d, "scenario.jsonl"))]
    return max(runs, key=lambda d: os.path.getmtime(os.path.join(d, "scenario.jsonl"))) if runs else None


def events(run: str):
    out = []
    try:
        with open(os.path.join(run, "scenario.jsonl"), encoding="utf-8") as fh:
            for line in fh:
                try:
                    out.append(json.loads(line))
                except ValueError:
                    pass
    except OSError:
        pass
    return out


def shoot(url: str, path: str, size: str) -> bool:
    cmd = [CHROME, "--headless=new", "--no-sandbox", "--disable-gpu", "--hide-scrollbars", f"--window-size={size}",
           "--virtual-time-budget=6000", f"--screenshot={path}", url]
    r = subprocess.run(cmd, capture_output=True, timeout=120)
    return r.returncode == 0 and os.path.exists(path)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="screenshots of the dashboard during a live series")
    ap.add_argument("--series", required=True, help="series name under runs/stand (v2r2)")
    ap.add_argument("--url", default="http://127.0.0.1:8090/")
    ap.add_argument("--out", default=None, help="directory of the screenshots (default ~/screens/<series>)")
    ap.add_argument("--after", type=float, default=8.0, help="seconds after an attack start (default 8)")
    ap.add_argument("--every", type=float, default=120.0, help="periodic screenshot interval, s (default 120)")
    ap.add_argument("--size", default="1600,1250", help="window size WIDTH,HEIGHT")
    ap.add_argument("--idle-min", type=float, default=20.0, help="stop after this many minutes without a live run")
    args = ap.parse_args(argv)
    if CHROME is None:
        print("no Chrome / Chromium found", file=sys.stderr)
        return 1
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    series_dir = os.path.join(root, "runs", "stand", args.series)
    out = args.out or os.path.expanduser(f"~/screens/{args.series}")
    os.makedirs(out, exist_ok=True)
    done, last_periodic, idle_since = set(), {}, None
    print(f"shots of {args.url} for runs/stand/{args.series} -> {out}  (Chrome: {CHROME}; Ctrl+C to stop)", flush=True)
    while True:
        run = newest_run(series_dir)
        if run is None:
            time.sleep(5)
            continue
        name = os.path.basename(run)
        ev = events(run)
        t0 = next((e["t"] for e in ev if e.get("event") == "run_start"), None)
        ended = any(e.get("event") in ("run_end", "discard") for e in ev)
        now = time.time()
        if ended:
            idle_since = idle_since or now
            if now - idle_since > 60 * args.idle_min:
                print("no live run for %g min: done" % args.idle_min, flush=True)
                return 0
            time.sleep(5)
            continue
        idle_since = None
        if t0 is None:
            time.sleep(2)
            continue
        n = 0
        for e in ev:
            if e.get("event") != "attack_start":
                continue
            n += 1
            key = (name, n)
            if key in done or now < e["t"] + args.after:
                continue
            kind = (e.get("params") or {}).get("kind", "")
            path = os.path.join(out, f"{name}_ep{n}_{e.get('class', '')}_{kind}.png")
            ok = shoot(args.url, path, args.size)
            print(time.strftime("%H:%M:%S"), ("saved " if ok else "FAILED ") + path, flush=True)
            done.add(key)
        if now - last_periodic.get(name, 0) >= args.every:
            path = os.path.join(out, f"{name}_t{int(now - t0):04d}.png")
            ok = shoot(args.url, path, args.size)
            print(time.strftime("%H:%M:%S"), ("saved " if ok else "FAILED ") + path, flush=True)
            last_periodic[name] = now
        time.sleep(2)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        pass
