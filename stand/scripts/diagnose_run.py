"""Where a testbed run loses ticks: per class of the scenario, how late the Ryu snapshots and the
twin messages were, and the controller's Packet-In rate. Run from the repository root with the
venv active (no root needed, also while a series is running):

    python stand/scripts/diagnose_run.py runs/stand/s2/r01 [runs/stand/s2/r02 ...]
    python stand/scripts/diagnose_run.py --telemetry run_replay.jsonl runs/stand/main/r01

Columns (ticks after the warm-up, by the class of the scenario at the tick end):
  ticks        grid ticks of this class
  accepted     share of these ticks whose message reached the twin within its deadline
  ryu p50/p95  collected_at - timestamp of the Ryu snapshots, ms (when Ryu sent the snapshot,
               after the grid point; it waits for the replies at most DTCG_DEADLINE_MS)
  >30          share of the snapshots that Ryu sent more than 30 ms after the grid point
  twin p50/p95 received_at - timestamp of the messages (what the check calls the delay), ms
  late         share of the messages later than the twin's deadline
  PIN/s, FM/s  controller node's packet_in_rate and flow_mod_rate (median / max)
  CPU %        controller node's cpu_util: CPU of the Ryu process in % of one core (median / max)
With the flow-table cache (DTCG_FLOW_CACHE=1) the last cache line of ryu.log is shown as well.
"""
from __future__ import annotations

import argparse
import gzip
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
if os.path.join(REPO, "src") not in sys.path:
    sys.path.insert(0, os.path.join(REPO, "src"))

from dt_catgard.data.stand import labels_from_scenario, read_messages, read_scenario  # noqa: E402
from dt_catgard.schema import CLASSES, NODE_INDEX  # noqa: E402

RAW_RE = re.compile(r'"received_at":\s*([-0-9.eE+]+),\s*"snapshot":\s*\{.*?"timestamp":\s*([-0-9.eE+]+)'
                    r'.*?"collected_at":\s*([-0-9.eE+]+)')
SHORT = {"Normal": "Normal", "DDoS": "DDoS", "FlowTableSaturation": "FTS", "ControlPlaneFlood": "CPF",
         "PolicyViolation": "PolicyViol"}


def raw_times(path: str) -> np.ndarray:
    """(timestamp, collected_at) of every recorded Ryu snapshot."""
    out = []
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            m = RAW_RE.search(line[:800])
            if m:
                out.append((float(m.group(2)), float(m.group(3))))
    return np.array(out, dtype=float).reshape(-1, 2)


def count(path: str, pattern: str) -> int:
    if not os.path.exists(path):
        return -1
    with open(path, encoding="utf-8", errors="replace") as fh:
        return sum(1 for l in fh if pattern in l)


def pct(a, q):
    return "%.0f" % np.percentile(a, q) if len(a) else "-"


def share(mask):
    return "%.0f%%" % (100 * mask.mean()) if len(mask) else "-"


def diagnose(run: str, telemetry: str, deadline_ms: float, tick_s: float = 0.1) -> None:
    events = read_scenario(os.path.join(run, "scenario.jsonl"))
    t = {e["event"]: e["t"] for e in events if e["event"] in ("run_start", "warmup_end", "run_end")}
    msgs = read_messages(os.path.join(run, telemetry))
    if "run_start" not in t or not msgs:
        print("%s: no run_start or no messages" % run)
        return
    t0 = t.get("warmup_end", t["run_start"])
    t1 = t.get("run_end", max(m.timestamp for m in msgs))
    grid = np.arange(np.ceil(t0 / tick_s) * tick_s, t1, tick_s)
    grid_lab = labels_from_scenario(events, grid)

    m_ts = np.array([m.timestamp for m in msgs])
    keep = (m_ts >= t0 - 1e-6) & (m_ts < t1)
    msgs = [m for m, k in zip(msgs, keep) if k]
    m_ts = m_ts[keep]
    m_delay = np.array([m.received_at - m.timestamp for m in msgs]) * 1000.0
    m_lab = labels_from_scenario(events, m_ts)
    nv = np.stack([np.asarray(m.node_values, dtype=float) for m in msgs]) if msgs else np.zeros((0, 1, 16))
    pin = nv[:, 0, NODE_INDEX["packet_in_rate"]] if len(nv) else np.zeros(0)
    fm = nv[:, 0, NODE_INDEX["flow_mod_rate"]] if len(nv) else np.zeros(0)
    cpu = nv[:, 0, NODE_INDEX["cpu_util"]] if len(nv) else np.zeros(0)

    raw_path = os.path.join(run, "snapshots.jsonl.gz")
    raw = raw_times(raw_path) if os.path.exists(raw_path) else np.zeros((0, 2))
    if len(raw):
        raw = raw[(raw[:, 0] >= t0 - 1e-6) & (raw[:, 0] < t1)]
    r_delay = (raw[:, 1] - raw[:, 0]) * 1000.0 if len(raw) else np.zeros(0)
    r_lab = labels_from_scenario(events, raw[:, 0]) if len(raw) else np.zeros(0, dtype=int)

    ctl = [e.get("controller_connection") for e in events if e["event"] == "run_start"]
    print("== %s (%s): %.0f s after warm-up; ryu.log: %d disconnected, %d reconnected; collector: %s"
          % (run, telemetry, t1 - t0, count(os.path.join(run, "ryu.log"), "disconnected"),
             count(os.path.join(run, "ryu.log"), "reconnected"),
             _skipped(os.path.join(run, "collector.log"))))
    print("   controller connection: %s" % (ctl[0] if ctl and ctl[0] else "not logged (before 13.10.2026)"))
    cache = last_line(os.path.join(run, "ryu.log"), "flow-table cache after")
    if cache:
        print("   " + cache[cache.index("flow-table cache"):][:300])
    hdr = "%-10s %6s %8s %12s %5s %12s %5s %13s %13s %11s" % ("class", "ticks", "accepted", "ryu p50/p95", ">30",
                                                             "twin p50/p95", "late", "PIN/s p50/max", "FM/s p50/max",
                                                             "CPU% p50/max")
    print("   " + hdr)
    for k, c in list(enumerate(CLASSES)) + [(-1, "all")]:
        g = grid_lab == k if k >= 0 else np.ones(len(grid_lab), bool)
        mm = m_lab == k if k >= 0 else np.ones(len(m_lab), bool)
        rr = r_lab == k if k >= 0 else np.ones(len(r_lab), bool)
        if not g.any():
            continue
        ok = (m_delay[mm] <= deadline_ms).sum()
        print("   %-10s %6d %8s %12s %5s %12s %5s %13s %13s %11s" % (
            SHORT.get(c, c), g.sum(), "%.0f%%" % (100.0 * ok / g.sum()),
            "%s/%s" % (pct(r_delay[rr], 50), pct(r_delay[rr], 95)), share(r_delay[rr] > 30.0),
            "%s/%s" % (pct(m_delay[mm], 50), pct(m_delay[mm], 95)), share(m_delay[mm] > deadline_ms),
            "%s/%s" % (_q(pin[mm], 50), _q(pin[mm], 100)), "%s/%s" % (_q(fm[mm], 50), _q(fm[mm], 100)),
            "%s/%s" % (_q(cpu[mm], 50), _q(cpu[mm], 100))))


def last_line(path: str, text: str) -> str:
    if not os.path.exists(path):
        return ""
    last = ""
    with open(path, encoding="utf-8", errors="replace") as fh:
        for l in fh:
            if text in l:
                last = l.strip()
    return last


def _q(a, q):
    a = a[np.isfinite(a)]
    return "%.0f" % np.percentile(a, q) if len(a) else "-"


def _skipped(path: str) -> str:
    if not os.path.exists(path):
        return "no log"
    last = ""
    with open(path, encoding="utf-8", errors="replace") as fh:
        for l in fh:
            m = re.search(r"(\d+) skipped \(late\)", l)
            if m:
                last = m.group(1)
    return ("%s snapshots skipped (late)" % last) if last else "no skip count"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--telemetry", default="run.jsonl", help="telemetry file name in the run directory")
    ap.add_argument("--deadline-ms", type=float, default=50.0, help="twin deadline (TwinCfg.deadline_ms)")
    args = ap.parse_args(argv)
    for r in args.runs:
        diagnose(r.rstrip("/"), args.telemetry, args.deadline_ms)
    return 0


if __name__ == "__main__":
    sys.exit(main())
