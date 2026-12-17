"""Check of the closed-loop pilot run before the series v2cl (ЗАПУСК.md п. 7): did the loop work on the stand, and
which mode of the rollback checks the series takes by the rule recorded before the pilot.

Working (all required): the scenario ran to its end; the loop started, was armed and ended by itself; no failed
decision step and no failed REST call; decisions for at least 90 % of the ticks after the warm-up; telemetry and
snapshots arrived; at least two episodes got an installed policy; the decision lag p95 below 0.5 s; the recording
is not rejected (check.json).

Rule of the rollback mode (п. 7): if a policy was rolled back by the checks of section 2.5 during an attack episode
(between its attack_start and attack_end), the series runs the checks in shadow mode; otherwise as declared.

    python stand/scripts/closed_loop_pilot_check.py runs/stand/v2cl_pilot/p01
Exit code: 0 -- works, rollback checks "on"; 10 -- works, "shadow"; 1 -- the pilot failed (no series).
"""
from __future__ import annotations

import csv
import gzip
import json
import os
import sys

import numpy as np


def main(argv=None) -> int:
    run = (argv or sys.argv[1:])[0]
    out = []
    ok = True

    def need(cond: bool, text: str) -> None:
        nonlocal ok
        out.append(("ok  " if cond else "FAIL") + "  " + text)
        ok = ok and bool(cond)

    scen = [json.loads(l) for l in open(os.path.join(run, "scenario.jsonl"), encoding="utf-8") if l.strip()]
    t0 = next((e["t"] for e in scen if e["event"] == "run_start"), None)
    warm = next((e["t"] for e in scen if e["event"] == "warmup_end"), None)
    end = next((e for e in scen if e["event"] in ("run_end", "run_discarded")), None)
    need(t0 is not None and warm is not None and end is not None and end["event"] == "run_end"
         and not end.get("interrupted"), "scenario ran to its end")
    starts = {e["id"]: e for e in scen if e["event"] == "attack_start"}
    ends = {e["id"]: e["t"] for e in scen if e["event"] == "attack_end"}
    p = os.path.join(run, "closed_loop.jsonl")
    ev = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()] if os.path.exists(p) else []
    kinds = {e.get("event") for e in ev}
    need({"closed_loop_start", "armed", "closed_loop_end"} <= kinds, "loop started, armed and ended")
    fin = next((e for e in ev if e.get("event") == "closed_loop_end"), {})
    need(fin.get("stopped_by_signal") is False, "loop ended by itself at the end of the run")
    errs = [e for e in ev if e.get("event") in ("step_error", "shutdown_error")]
    need(not errs, f"failed decision steps: {len(errs)}" + (f" ({errs[0].get('error')})" if errs else ""))
    rest = [e for e in ev if e.get("event") == "rest"]
    bad = [e for e in rest if e.get("error")]
    need(not bad, f"REST calls {len(rest)}, failed {len(bad)}" + (f" ({bad[0].get('error')})" if bad else ""))
    rows = []
    p = os.path.join(run, "closed_loop_decisions.csv.gz")
    if os.path.exists(p):
        with gzip.open(p, "rt", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
    expect = int(((end["t"] if end else 0.0) - (warm or 0.0)) / 0.1) if (end and warm) else 0
    armed = [r for r in rows if r.get("armed") in ("1", "True")]
    need(expect > 0 and len(armed) >= 0.9 * expect, f"decisions after the warm-up: {len(armed)} of ~{expect} ticks")
    need(fin.get("messages", 0) > 0.8 * max(len(rows), 1) and fin.get("snapshots", 0) > 0.8 * max(len(rows), 1),
         f"telemetry messages {fin.get('messages')}, snapshots {fin.get('snapshots')}, ticks {len(rows)}")
    lag = [float(r["lag_ms"]) for r in rows if r.get("lag_ms") not in (None, "")]
    p95 = float(np.percentile(lag, 95)) if lag else float("inf")
    need(p95 < 500.0, f"decision lag p95 {p95:.0f} ms, max {max(lag) if lag else float('nan'):.0f} ms")
    when = (lambda e: t0 + float(e["now"]) + 0.15)
    inst = [e for e in ev if e.get("event") == "response" and e.get("applied")]
    per_ep = {}
    for i, s in starts.items():
        a, b = s["t"] - 1.0, ends.get(i, s["t"]) + 5.0
        per_ep[i] = [e for e in inst if a <= when(e) <= b]
    n_ep = sum(1 for v in per_ep.values() if v)
    need(n_ep >= 2, f"episodes with an installed policy: {n_ep} of {len(starts)}")
    chk = {}
    p = os.path.join(run, "check.json")
    if os.path.exists(p):
        chk = json.load(open(p))
    need(chk.get("verdict") not in (None, "FAIL"), f"recording check: {chk.get('verdict')}")
    # rule of the rollback mode
    rb = [e for e in ev if e.get("event") == "rollback"]
    during = [e for e in rb if any(s["t"] <= when(e) <= ends.get(i, s["t"]) for i, s in starts.items())]
    out.append(f"info  rollbacks {len(rb)}, during attack episodes {len(during)}"
               + "".join(f"\n        t = {when(e) - t0:.1f} s: {'; '.join(e.get('reasons') or [])}" for e in during))
    out.append(f"info  releases {sum(1 for e in ev if e.get('event') == 'release')}; installs per episode: "
               + ", ".join(f"{i}:{starts[i]['class']} {len(v)}" for i, v in sorted(per_ep.items())))
    mode = "shadow" if during else "on"
    out.append(f"{'PILOT OK' if ok else 'PILOT FAILED'}; rollback checks of the series: {mode}")
    text = "\n".join(out)
    print(text)
    with open(os.path.join(run, "pilot_check.txt"), "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    if not ok:
        return 1
    return 10 if mode == "shadow" else 0


if __name__ == "__main__":
    sys.exit(main())
