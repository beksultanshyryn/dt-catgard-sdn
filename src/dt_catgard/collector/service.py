"""Collector service: UDP snapshots from Ryu -> FeatureCollector -> TelemetryMessage.

Usage on the testbed (see stand/README.md)::

    python -m dt_catgard.collector.service --listen 0.0.0.0:9500 --topology fig3_1 \
        --out runs/r01/run.jsonl --raw runs/r01/snapshots.jsonl --scenario runs/r01/scenario.jsonl

``--out`` records one TelemetryMessage per line (fields seq, tick, timestamp,
received_at, node_values, edge_values with null for NaN, schema_version,
topology_version, meta): the input of ``dtcg build-dataset --telemetry``.
``--raw`` keeps the raw snapshots, so features can be recomputed offline with
``--replay snapshots.jsonl.gz``. With ``--scenario`` the collector follows the
scenario log: it takes the run origin from ``run_start`` (ticks are counted
from it) and freezes delay baselines at ``warmup_end``.

Flow tables are processed after the message of the tick is out (FeatureCollector
``defer_flows``); their features arrive with the next message. With ``--flow-workers K``
(default 4 when listening, 0 for a replay; DTCG_FLOW_WORKERS sets the default) the
tables of a tick are processed by K worker processes, one per group of switches,
with the same results (collector/flowpool.py). The raw recording
(``--raw``) is compressed and written by a separate thread, and the cyclic garbage
collector runs with a large young-generation threshold (``collector_gc``), so that
neither stalls the loop.

Replay reproduces the timing of the live collector: a snapshot reaches the
collector when the Ryu app sent it (``collected_at``, same clock on one machine)
and waits while the collector is busy; the message is ready after parsing and
the per-tick features, and the collector is busy afterwards with the deferred
flow tables. The processing times are measured during the replay itself, i.e. on
the machine that replays. ``--replay-recorded-times`` uses the arrival times
recorded live instead (which include the waiting caused by the collector that
ran then). ``--timing-log`` writes the times of every snapshot (arrival, start,
parse, message, flow tables, flows in the snapshot) for the timing report.
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import json
import os
import signal
import sys
import time
from typing import Callable, Iterable, List, Optional, Tuple

from ..config import GeneratorCfg
from ..telemetry import TelemetryMessage
from ..topology import Topology
from .features import FeatureCollector, StaleSnapshot
from .inventory import topology_from_args
from .receiver import (Received, SnapshotWriter, TelemetryWriter, UdpReceiver, iter_ordered,
                       read_snapshots)
from .snapshot import Snapshot, json_parser, loads

# young-generation threshold of the cyclic GC in the collector loop (default 700): a snapshot of a
# large flow table creates tens of thousands of short-lived containers, which with the default
# thresholds means dozens of collections per snapshot and now and then a full one of tens of ms
GC_THRESHOLDS = (100_000, 50, 100)


@contextlib.contextmanager
def collector_gc():
    """Cyclic garbage collection while the collector loop runs: what exists at the start (modules,
    topology, numpy) is frozen out of the collections, and the young generation is collected after
    GC_THRESHOLDS[0] net allocations. The data are freed by reference counting as before; only the
    timing of the cycle collector changes, never a value. The previous settings are restored."""
    old = gc.get_threshold()
    gc.collect()
    gc.freeze()
    gc.set_threshold(*GC_THRESHOLDS)
    try:
        yield
    finally:
        gc.set_threshold(*old)
        gc.unfreeze()


class CollectorService:
    """Glue: snapshots (live or replayed) -> features -> callback(TelemetryMessage)."""

    def __init__(self, topology: Topology, callback: Optional[Callable[[TelemetryMessage], None]] = None,
                 tick_s: float = 0.1, tcam_capacity: Optional[int] = None, warmup_s: Optional[float] = None,
                 telemetry_out: Optional[str] = None, raw_out: Optional[str] = None,
                 scenario_path: Optional[str] = None, timestamp_mode: str = "measured",
                 live_skip_late_s: float = 1.0, defer_flows: bool = True, flow_workers: int = 0):
        self.topology = topology
        if scenario_path and warmup_s is None:
            warmup_s = float("inf")      # the warm-up ends with the scenario's warmup_end event
        self.features = FeatureCollector(topology, tick_s=tick_s, tcam_capacity=tcam_capacity,
                                         warmup_s=warmup_s, timestamp_mode=timestamp_mode,
                                         defer_flows=defer_flows, flow_workers=flow_workers)
        self.callback = callback
        self.tel_writer = TelemetryWriter(telemetry_out) if telemetry_out else None
        self.raw_writer = SnapshotWriter(raw_out, background=True) if raw_out else None
        self.scenario_path = scenario_path
        self._scenario_pos = 0
        self._scenario_pending: List[dict] = []
        self.n_messages = 0
        self.n_stale = 0
        self.n_skipped_late = 0
        self.running = False
        self.live = False
        # ASSUMPTION: live mode computes no features for a snapshot that waited longer than this
        # (its message would miss the twin's 50 ms deadline anyway); the raw snapshot is still
        # recorded, so --replay recomputes the complete stream offline
        self.live_skip_late_s = float(live_skip_late_s)

    # --------------------------------------------------------- scenario log
    def _follow_scenario(self, now: Optional[float] = None) -> None:
        """Read new lines of the scenario log and apply the events that happened by ``now``
        (live: every event in the file; replay: by the time of the snapshot being processed):
        run_start -> origin, warmup_end -> delay baselines."""
        if self.scenario_path and os.path.exists(self.scenario_path):
            with open(self.scenario_path, "r", encoding="utf-8") as fh:
                fh.seek(self._scenario_pos)
                while True:
                    line = fh.readline()
                    if not line or not line.endswith("\n"):
                        break
                    self._scenario_pos = fh.tell()
                    try:
                        ev = json.loads(line)
                    except ValueError:
                        continue
                    if ev.get("event") in ("run_start", "warmup_end"):
                        self._scenario_pending.append(ev)
        keep = []
        for ev in self._scenario_pending:
            if now is not None and float(ev.get("t", 0.0)) > now:
                keep.append(ev)
            elif ev["event"] == "run_start" and self.features.origin is None:
                self.features.set_origin(float(ev["t"]))
            elif ev["event"] == "warmup_end" and not self.features.warmup_over:
                self.features.end_warmup()
        self._scenario_pending = keep

    # ------------------------------------------------------------- process
    def process(self, snap: Snapshot, received_at: float, raw_text: Optional[str] = None) -> Optional[TelemetryMessage]:
        """Per-tick features of one snapshot -> message (written / passed to the callback) at once;
        then the deferred flow tables and the raw recording, which do not delay the message."""
        self._follow_scenario()
        try:
            msg = self._message(snap, received_at)
            if msg is not None:
                self._emit(msg)
            return msg
        finally:
            self.features.finish()
            if self.raw_writer is not None:
                self.raw_writer.write(snap, received_at, text=raw_text)

    def _message(self, snap: Snapshot, received_at: float) -> Optional[TelemetryMessage]:
        if self.live and time.time() - float(received_at) > self.live_skip_late_s:
            self.n_skipped_late += 1
            return None
        if self.scenario_path and self.features.origin is None:
            return None          # run not started yet: nothing to number ticks from
        if self.features.origin is not None and \
                int(snap.tick) <= int(round(self.features.origin / self.features.tick_s)):
            return None          # snapshot of a tick that ends at or before run start
        try:
            msg = self.features.update(snap, received_at=received_at)
            if self.live:
                # the twin sees the message when the collector has computed it: received_at is the
                # time the message is ready; the datagram arrival time is kept in meta
                msg.meta["snapshot_received_at"] = float(received_at)
                msg.received_at = max(float(received_at), time.time())
        except StaleSnapshot:
            self.n_stale += 1    # late / duplicate snapshot: the twin would reject its tick anyway
            return None
        return msg

    def _emit(self, msg: TelemetryMessage) -> None:
        self.n_messages += 1
        if self.tel_writer is not None:
            self.tel_writer.write(msg)
        if self.callback is not None:
            self.callback(msg)

    def process_many(self, items: Iterable[Received]) -> List[TelemetryMessage]:
        out = []
        for r in items:
            m = self.process(r.snapshot, r.received_at, r.text)
            if m is not None:
                out.append(m)
        return out

    # ---------------------------------------------------------------- loops
    def serve(self, host: str, port: int, duration_s: Optional[float] = None, log=print) -> None:
        with collector_gc():
            self._serve(host, port, duration_s, log)

    def _serve(self, host: str, port: int, duration_s: Optional[float], log) -> None:
        rx = UdpReceiver(host, port, raw_flows=True)
        log(f"collector: listening on {rx.address[0]}:{rx.address[1]} for topology {self.topology.name} "
            f"(N={self.topology.n_nodes}, E={self.topology.n_edges}); JSON parser {json_parser()}, "
            f"GC thresholds {gc.get_threshold()}, raw recording in a background thread, flow tables "
            + (f"in {self.features.flow_workers} worker processes" if self.features.flow_workers
               else "in the collector loop"))
        self.running = True
        self.live = True
        t_end = None if duration_s is None else time.time() + duration_s
        last_report = time.time()
        try:
            while self.running and (t_end is None or time.time() < t_end):
                self.process_many(rx.poll(timeout=0.01))
                if time.time() - last_report >= 10.0:
                    st = rx.stats
                    log(f"collector: {self.n_messages} messages, {self.n_stale} stale, "
                        f"{self.n_skipped_late} skipped (late); datagrams={st.datagrams} "
                        f"bad={st.bad} dup={st.duplicates} late={st.late} overflow={st.dropped_overflow}")
                    last_report = time.time()
            self.process_many(rx.flush())
        finally:
            rx.close()
            self.close()

    def replay(self, raw_path: str, simulate_timing: bool = True, transfer_s: float = 0.0005,
               raw_write_bytes_per_s: Optional[float] = None, ideal: bool = False,
               timing_log: Optional[str] = None) -> int:
        """Recompute the messages of a raw recording (see the module doc for the timing).

        simulate_timing: arrival = collected_at + transfer_s, single-server queue with the
        processing times measured here. raw_write_bytes_per_s: None = the live collector records
        the raw snapshot in a background thread (this version); a rate models a collector that
        compressed it in its own loop (gzip after the message). False: the recorded arrival times,
        no queue. ideal: a collector without processing time -- every snapshot becomes a message at
        collected_at + transfer_s (the Ryu app's own timing is kept, the collector's backlog is
        not); for the offline evaluation of the detector. timing_log: JSON lines with the times of
        every snapshot (simulate_timing only)."""
        with collector_gc():
            return self._replay(raw_path, simulate_timing, transfer_s, raw_write_bytes_per_s, ideal, timing_log)

    def _replay(self, raw_path: str, simulate_timing: bool, transfer_s: float,
                raw_write_bytes_per_s: Optional[float], ideal: bool, timing_log: Optional[str]) -> int:
        from time import perf_counter
        from .receiver import _open_text
        n = 0
        t_free = float("-inf")
        tlog = open(timing_log, "w", encoding="utf-8") if timing_log and simulate_timing and not ideal else None
        if tlog is not None:
            tlog.write(json.dumps({"format": "dtcg-collector-timing-1", "raw": raw_path, "json": json_parser(),
                                   "gc_thresholds": list(gc.get_threshold()),
                                   "raw_write_bytes_per_s": raw_write_bytes_per_s}) + "\n")
        with _open_text(raw_path, "r") as fh:
            for line in fh:
                if not line.strip():
                    continue
                t0 = perf_counter()
                d = loads(line)
                snap = Snapshot.from_dict(d["snapshot"], raw_flows=True)
                parse_s = perf_counter() - t0
                recorded = float(d["received_at"])
                if ideal and snap.collected_at is not None:
                    arrival = float(snap.collected_at) + transfer_s
                    self._follow_scenario(float(snap.timestamp))
                    msg = self._message(snap, arrival)
                    if msg is not None:
                        msg.meta["snapshot_received_at"] = arrival
                        self._emit(msg)
                        n += 1
                    self.features.finish()
                    continue
                if not simulate_timing or snap.collected_at is None:
                    self._follow_scenario(float(snap.timestamp))
                    msg = self._message(snap, recorded)
                    if msg is not None:
                        self._emit(msg)
                        n += 1
                    self.features.finish()
                    continue
                arrival = float(snap.collected_at) + transfer_s
                start = max(arrival, t_free)
                n_flows = 0 if tlog is None else sum(len(sw.flows) for sw in snap.switches if sw.flows is not None)
                if start - arrival > self.live_skip_late_s:     # the live collector skips it
                    self.n_skipped_late += 1
                    t_free = start + parse_s
                    if tlog is not None:
                        tlog.write(json.dumps({"seq": snap.seq, "tick": snap.tick, "arrival": arrival, "start": start,
                                               "parse_s": parse_s, "skipped": True, "flows": n_flows}) + "\n")
                    continue
                self._follow_scenario(float(snap.timestamp))
                t1 = perf_counter()
                msg = self._message(snap, arrival)
                message_s = perf_counter() - t1
                ready = start + parse_s + message_s
                if msg is not None:
                    msg.meta["snapshot_received_at"] = arrival
                    msg.received_at = ready
                    self._emit(msg)
                    n += 1
                t2 = perf_counter()
                self.features.finish()
                finish_s = perf_counter() - t2
                raw_s = 0.0 if raw_write_bytes_per_s is None else len(line) / float(raw_write_bytes_per_s)
                t_free = ready + finish_s + raw_s
                if tlog is not None:
                    tlog.write(json.dumps({"seq": snap.seq, "tick": snap.tick, "arrival": arrival, "start": start,
                                           "parse_s": parse_s, "message_s": message_s, "finish_s": finish_s,
                                           "raw_s": raw_s, "flows": n_flows,
                                           "message": msg is not None}) + "\n")
        if tlog is not None:
            tlog.close()
        self.close()
        return n

    def stop(self, *_args) -> None:
        self.running = False

    def close(self) -> None:
        for w in (self.tel_writer, self.raw_writer):
            if w is not None:
                w.close()
        self.tel_writer = self.raw_writer = None
        self.features.close()


def _parse_listen(s: str) -> Tuple[str, int]:
    host, _, port = s.rpartition(":")
    return host or "0.0.0.0", int(port)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m dt_catgard.collector.service",
                                 description="DT-CATGARD telemetry collector (Ryu snapshots -> telemetry JSONL)")
    ap.add_argument("--listen", default="0.0.0.0:9500", help="UDP address the Ryu app sends to")
    ap.add_argument("--topology", default="fig3_1", help="fig3_1 | scaled")
    ap.add_argument("--switches", type=int, default=None)
    ap.add_argument("--hosts", type=int, default=None)
    ap.add_argument("--out", default="run.jsonl", help="telemetry messages (JSON lines)")
    ap.add_argument("--raw", default=None, help="also record raw snapshots (JSON lines)")
    ap.add_argument("--scenario", default=None, help="scenario log to follow (run_start, warmup_end)")
    ap.add_argument("--replay", default=None, help="recompute features from a raw snapshot recording")
    ap.add_argument("--replay-recorded-times", action="store_true",
                    help="replay with the arrival times recorded live (default: reproduce the live timing)")
    ap.add_argument("--replay-ideal-collector", action="store_true",
                    help="replay as if the collector took no time: message at the Ryu app's send time")
    ap.add_argument("--timing-log", default=None,
                    help="replay reproducing the live timing: write the times of every snapshot (JSON lines)")
    ap.add_argument("--tick-ms", type=float, default=100.0)
    ap.add_argument("--tcam-capacity", type=int, default=None,
                    help=f"flow-table limit (default GeneratorCfg.tcam_capacity = {GeneratorCfg().tcam_capacity})")
    ap.add_argument("--duration", type=float, default=None, help="stop after this many seconds")
    ap.add_argument("--timestamp", choices=("measured", "grid"), default="measured",
                    help="message timestamp: time the stats were requested (default) or the nominal tick end")
    ap.add_argument("--forward", default=None,
                    help="also send every telemetry message as one UDP datagram (JSON) to host:port "
                         "(the closed loop of stand/scripts/closed_loop.py)")
    ap.add_argument("--flow-workers", type=int, default=None,
                    help="worker processes for the deferred flow tables (default: DTCG_FLOW_WORKERS, else 4 when "
                         "listening and 0 for a replay; 0 = in the collector loop; the same messages either way)")
    args = ap.parse_args(argv)
    workers = args.flow_workers
    if workers is None:
        env = os.environ.get("DTCG_FLOW_WORKERS", "").strip()
        workers = int(env) if env else (0 if args.replay else 4)

    topo = topology_from_args(args.topology, args.switches, args.hosts)
    callback = None
    if args.forward and not args.replay:
        import socket
        from .receiver import message_to_dict
        fwd_host, fwd_port = _parse_listen(args.forward)
        fwd_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

        def callback(msg: TelemetryMessage) -> None:
            data = json.dumps(message_to_dict(msg), separators=(",", ":"), allow_nan=False).encode("utf-8")
            try:
                fwd_sock.sendto(data, (fwd_host, fwd_port))
            except OSError:
                pass          # the closed loop is not listening (yet): the message is still recorded
    svc = CollectorService(topo, callback=callback, tick_s=args.tick_ms / 1000.0, tcam_capacity=args.tcam_capacity,
                           telemetry_out=args.out, raw_out=None if args.replay else args.raw,
                           scenario_path=args.scenario, timestamp_mode=args.timestamp, flow_workers=workers)
    if args.replay:
        n = svc.replay(args.replay, simulate_timing=not args.replay_recorded_times,
                       ideal=args.replay_ideal_collector, timing_log=args.timing_log)
        print(f"collector: {n} messages written to {args.out}")
        return 0
    host, port = _parse_listen(args.listen)
    signal.signal(signal.SIGTERM, svc.stop)
    signal.signal(signal.SIGINT, svc.stop)
    svc.serve(host, port, duration_s=args.duration, log=lambda m: print(m, file=sys.stderr, flush=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
