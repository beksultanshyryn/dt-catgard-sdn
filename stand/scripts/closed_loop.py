"""Algorithm 1 in the loop of the live stand: the detector decides when and how to respond
(experiment 7 of ЗАПУСК.md, «Реагирование на стенде»; reviewer's remark of the pre-defence, 20.10.2026).

Started by stand/scripts/run_stand.sh with DTCG_CLOSED_LOOP=1 (or its options, e.g. "--dry-run"). Inputs:
  * telemetry messages of the collector, forwarded over UDP (collector --forward 127.0.0.1:9502): the input of
    the twin and of the detector, offered tick by tick at the decision deadline (configs/stand.yaml: 50 ms);
  * raw snapshots of the Ryu app (DTCG_MIRROR 127.0.0.1:9501): the response module's twin state of the stand
    (aggregates, rules, tables) for the response context;
  * the scenario log only for the run origin (tick numbering, as the collector) and the end of the warm-up
    (the loop is armed from then on), and to stop at the end of the run. No attack information of the
    scenario reaches a decision.
Each tick: twin -> ensemble -> calibration -> forecast residual -> risk -> level; at level 1 / 2 and with the
state fresh enough a policy is decided by ResponseEngine and installed through the Ryu REST API (with
--dry-run: decided and logged, nothing installed -- the control arm of the paired series); the policy in force
is released (rollback to version 0) when the hysteresis of (2.18) switches the response off, and checked
against the rollback triggers of section 2.5 once per second (dt_catgard.pipeline.closed_loop).

Output: --decisions (one CSV row per tick: detector, risk, level, action, response, policy version, lag of the
decision behind its deadline) and --out (JSON lines: start, armed, every response with its rules and timing,
releases, rollbacks, REST calls, end).

    python stand/scripts/closed_loop.py --scenario runs/stand/v2cl/inst/r601/scenario.jsonl --topology fig3_1 \\
        --out runs/stand/v2cl/inst/r601/closed_loop.jsonl --decisions runs/stand/v2cl/inst/r601/closed_loop_decisions.csv.gz \\
        --models-root ~/DT-CATGARD/runs/stand_v2_fig3_1 [--dry-run]
"""
from __future__ import annotations

import argparse
import collections
import csv
import gzip
import json
import math
import os
import signal
import socket
import struct
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
if os.path.join(REPO, "src") not in sys.path:
    sys.path.insert(0, os.path.join(REPO, "src"))

from dt_catgard.collector.receiver import message_from_dict  # noqa: E402
from dt_catgard.collector.snapshot import Reassembler, loads  # noqa: E402
from dt_catgard.config import load_config  # noqa: E402
from dt_catgard.data.build import make_topology  # noqa: E402
from dt_catgard.experiments.response_stand import inventory_for  # noqa: E402
from dt_catgard.pipeline.closed_loop import ClosedLoop, decision_row, load_detector  # noqa: E402
from dt_catgard.response import RyuRestAdapter  # noqa: E402
from dt_catgard.response.adapter import DryRunAdapter  # noqa: E402

STOP = {"flag": False}
CHECK_LAG_S = 0.25      # a due rollback check waits while the loop is more than this behind its deadline


SO_TIMESTAMPNS = getattr(socket, "SO_TIMESTAMPNS", 35)       # Linux: kernel receive time of every datagram
SCM_TIMESTAMPNS = getattr(socket, "SCM_TIMESTAMPNS", SO_TIMESTAMPNS)


def _sock(addr: str) -> socket.socket:
    host, _, port = addr.rpartition(":")
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.setsockopt(socket.SOL_SOCKET, SO_TIMESTAMPNS, 1)
    except OSError:
        pass
    for opt in (getattr(socket, "SO_RCVBUFFORCE", None), socket.SO_RCVBUF):   # FORCE works as root (sudo)
        if opt is None:
            continue
        try:
            s.setsockopt(socket.SOL_SOCKET, opt, 16 * 1024 * 1024)
            break
        except OSError:
            continue
    s.bind((host or "127.0.0.1", int(port)))
    s.settimeout(0.2)
    return s


def _receiver(sock: socket.socket, kind: str, inbox: collections.deque) -> None:
    """Every datagram with its arrival time -- the kernel's receive time (SO_TIMESTAMPNS), so that neither a busy
    decision step (an NSGA-II synthesis takes ~0.1 s) nor a long parse in the main thread (the GIL) makes data look
    late: a message meets the deadline or not by the time it arrived."""
    while not STOP["flag"]:
        try:
            data, anc, _, _ = sock.recvmsg(65535, 64)
        except socket.timeout:
            continue
        except OSError:
            break
        t = None
        for level, typ, cdata in anc:
            if level == socket.SOL_SOCKET and typ == SCM_TIMESTAMPNS and len(cdata) >= 16:
                sec, nsec = struct.unpack("qq", cdata[:16])
                t = sec + 1e-9 * nsec
        inbox.append((time.time() if t is None else t, kind, data))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--snapshots", default="127.0.0.1:9501", help="UDP address of the Ryu snapshot mirror")
    ap.add_argument("--telemetry", default="127.0.0.1:9502", help="UDP address of the collector's forwarded messages")
    ap.add_argument("--scenario", required=True)
    ap.add_argument("--topology", default="fig3_1")
    ap.add_argument("--config", default=os.path.join(REPO, "configs", "stand.yaml"))
    ap.add_argument("--models-root", default=os.environ.get("DTCG_MODELS_ROOT"),
                    help="runs/<data set> of the trained ensemble (dtcatgard/seed_*, common/scaler.json)")
    ap.add_argument("--ryu", default="http://127.0.0.1:8080")
    ap.add_argument("--out", required=True, help="events, JSON lines")
    ap.add_argument("--decisions", required=True, help="one row per tick, CSV (.gz)")
    ap.add_argument("--dry-run", action="store_true", help="decide and log, install nothing (control arm)")
    ap.add_argument("--no-release", action="store_true")
    ap.add_argument("--no-rollback-checks", action="store_true")
    ap.add_argument("--rollback-shadow", action="store_true",
                    help="evaluate the rollback triggers of section 2.5 and log the verdict, roll nothing back")
    ap.add_argument("--threads", type=int, default=2, help="torch threads of the detector")
    args = ap.parse_args(argv)
    if not args.models_root:
        raise SystemExit("--models-root (or DTCG_MODELS_ROOT) is required")

    def on_signal(*_):
        STOP["flag"] = True
    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)

    # the sockets first: nothing the stand sends is lost while the models load
    inbox: collections.deque = collections.deque()
    snap_sock, tel_sock = _sock(args.snapshots), _sock(args.telemetry)
    for sock, kind in ((snap_sock, "snap"), (tel_sock, "tel")):
        threading.Thread(target=_receiver, args=(sock, kind, inbox), daemon=True).start()

    import torch
    torch.set_num_threads(max(1, args.threads))
    cfg = load_config(args.config)
    topo = make_topology(args.topology)
    members, scaler, node_scale = load_detector(cfg, args.models_root)
    inv = inventory_for(args.topology, cfg.data.generator.tcam_capacity)
    adapter = DryRunAdapter() if args.dry_run else RyuRestAdapter(args.ryu, timeout_s=5.0)
    mode = "off" if args.no_rollback_checks else ("shadow" if args.rollback_shadow else "on")
    loop = ClosedLoop(cfg, topo, inv, members, scaler, node_scale, adapter, release=not args.no_release,
                      rollback_checks=mode)
    tick_s = loop.tick_s
    reasm = Reassembler()
    out = open(args.out, "a", encoding="utf-8")
    dec_fh = gzip.open(args.decisions, "wt", encoding="utf-8", newline="")
    writer = None
    n_rows = 0

    def log(rec):
        out.write(json.dumps(rec, default=str) + "\n")
        out.flush()

    log(dict(event="closed_loop_start", t=time.time(), dry_run=args.dry_run, release=not args.no_release,
             rollback_checks=mode, members=len(members), config=args.config,
             models_root=args.models_root, deadline_ms=cfg.twin.deadline_ms, theta_r=cfg.risk.theta_r,
             theta_high=cfg.risk.theta_high, freshness_min=cfg.twin.freshness_min, dwell_s=cfg.response.dwell_s))
    scen_pos, last_scan = 0, 0.0
    t0 = None
    next_tick = 0
    run_ended = False
    n_snap = n_msg = n_bad = 0
    max_lag = 0.0
    fwd_delay: list = []
    snaps: collections.deque = collections.deque()     # (arrival, snapshot), reassembled, in arrival order
    msgs: collections.deque = collections.deque()      # (arrival, datagram) of telemetry messages

    def drain() -> None:
        nonlocal n_bad
        while inbox:
            arrival, kind, data = inbox.popleft()
            if kind == "tel":
                msgs.append((arrival, data))
                continue
            try:
                text = reasm.feed(data)
            except ValueError:
                n_bad += 1
                continue
            if text is not None:
                snaps.append((arrival, loads(text)))

    warm = {"tick": None, "t": None}

    def scan_scenario() -> None:
        nonlocal scen_pos, t0, run_ended
        if not os.path.exists(args.scenario):
            return
        with open(args.scenario, "r", encoding="utf-8") as fh:
            fh.seek(scen_pos)
            chunk = fh.read()
        cut = chunk.rfind("\n") + 1
        scen_pos += len(chunk[:cut].encode("utf-8"))
        for line in chunk[:cut].splitlines():
            if not line.strip():
                continue
            e = json.loads(line)
            if e["event"] == "run_start" and t0 is None:
                t0 = float(e["t"])
                log(dict(event="run_start", t=t0, seed=e.get("seed")))
            elif e["event"] == "warmup_end" and warm["tick"] is None and t0 is not None:
                # armed from the first tick that ends after the warm-up (as replay_run)
                warm["tick"] = int(math.ceil((float(e["t"]) - t0) / tick_s))
                warm["t"] = float(e["t"])
            elif e["event"] in ("run_end", "run_discarded"):
                run_ended = True

    while not STOP["flag"]:
        if time.time() - last_scan >= 0.1:
            last_scan = time.time()
            scan_scenario()
        drain()
        if t0 is None:
            while snaps:                    # before the run: the stand's twin state follows the snapshots
                loop.on_snapshot(snaps.popleft()[1])
                n_snap += 1
            time.sleep(0.005)
            continue
        # every tick whose decision time has passed, with what had arrived by then (as offer_schedule):
        # snapshots up to the end of the tick (by their own time stamps, as online-stand), messages by arrival
        while time.time() - t0 >= loop.decision_time(next_tick) and not STOP["flag"]:
            dec_abs = t0 + loop.decision_time(next_tick)
            t_end = t0 + (next_tick + 1) * tick_s
            lag = time.time() - dec_abs
            if not loop.armed and warm["tick"] is not None and next_tick >= warm["tick"]:
                loop.armed = True
                log(dict(event="armed", t=time.time(), t_event=warm["t"], tick=next_tick))
            drain()
            while snaps and snaps[0][0] <= dec_abs and float(snaps[0][1].get("timestamp", 0.0)) <= t_end:
                loop.on_snapshot(snaps.popleft()[1])
                n_snap += 1
            while msgs and msgs[0][0] <= dec_abs:
                arrival, data = msgs.popleft()
                try:
                    msg = message_from_dict(json.loads(data))
                except (ValueError, KeyError, TypeError):
                    n_bad += 1
                    continue
                fwd_delay.append(arrival - msg.received_at)     # collector ready -> here
                msg.timestamp -= t0
                msg.received_at -= t0
                loop.on_message(msg, arrival - t0)
                n_msg += 1
            try:
                r, ev = loop.step(next_tick, checks=lag < CHECK_LAG_S)
            except Exception as exc:          # noqa: BLE001 -- one failed tick must not stop the loop
                import traceback
                log(dict(event="step_error", tick=next_tick, error=str(exc), trace=traceback.format_exc()[-2000:]))
                next_tick += 1
                continue
            row = decision_row(next_tick, r, loop)
            row["lag_ms"] = round(1000.0 * lag, 1)
            row["t_wall"] = round(time.time(), 3)
            max_lag = max(max_lag, lag)
            if writer is None:
                writer = csv.DictWriter(dec_fh, fieldnames=list(row.keys()))
                writer.writeheader()
            writer.writerow(row)
            n_rows += 1
            if n_rows % 50 == 0:
                dec_fh.flush()
            for e in ev:
                log(e)
            next_tick += 1
            if time.time() - last_scan >= 0.1:      # also while catching up: run end, arming
                last_scan = time.time()
                scan_scenario()
        if run_ended:
            break
        time.sleep(max(0.0, min(0.005, t0 + loop.decision_time(next_tick) - time.time())))
    STOP["flag"] = True
    for e in loop.shutdown():
        log(e)
    fd = sorted(fwd_delay)
    pct = (lambda f: round(1000.0 * fd[min(len(fd) - 1, int(f * len(fd)))], 2) if fd else None)
    log(dict(event="closed_loop_end", t=time.time(), ticks=next_tick, snapshots=n_snap, messages=n_msg,
             bad_datagrams=n_bad, max_lag_ms=round(1000.0 * max_lag, 1), stopped_by_signal=not run_ended,
             rollback_checks_deferred=loop.checks_deferred, baseline_updates_deferred=loop.baseline_deferred,
             message_delay_ms=dict(p50=pct(0.5), p95=pct(0.95), p99=pct(0.99), max=pct(1.0))))
    dec_fh.close()
    out.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
