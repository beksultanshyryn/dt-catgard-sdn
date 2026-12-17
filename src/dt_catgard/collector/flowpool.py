"""Deferred flow tables of several switches at once, in worker processes (FeatureCollector flow_workers).

The flow tables of a tick are the collector's expensive part: about 5 us per rule in Python, so a tick
whose tables hold 25 000 rules (flow-table saturation on scaled_10x50) kept FeatureCollector.finish busy
for up to 115 ms, longer than the tick, and the next snapshot waited for it (pilot run v2s_pilot/p02,
16.10.2026: 41 % of the flow-table-saturation ticks late, every other class under 2 %).

Every switch's flow-table state belongs to that switch alone (parse cache, counters of its previous
table, pending handshakes, decoder cache), and so do the node values its table gives (the switch and its
hosts) and the rules of the edges observed at it (every directed edge is observed at one switch). Only
the path stretch combines switches. So the switches are dealt to K worker processes (switch i of the
topology to worker i mod K: the switches that take their turn of the flow-table poll together land on
different workers), each worker runs FeatureCollector._flows for its switches on its own state, in queue
order, and returns the node rows, per edge the flow means and the ordered (host pair, packets) list, and
the switches at which each host pair carried packets. The main process combines them and computes the
path stretch as _edge_flows does, in the same order: every message is the same, bit for bit, as without
workers (tests/test_collector_equivalence.py). FeatureCollector.finish returns when the workers are done,
so the service loop and the timing model of its replay are unchanged; the tables of a tick just take as
long as the largest one instead of all of them.
"""
from __future__ import annotations

import gc
import multiprocessing as mp
import signal
import traceback
from typing import Any, Dict, List, Optional, Tuple

from .snapshot import OFTable

_KEEP_TOKENS = 8          # approved sets a worker keeps (they change with the policy, rarely)


def _worker(conn, topology, kwargs: Dict[str, Any]) -> None:
    """Worker process: a FeatureCollector that only ever processes flow tables of its switches."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)       # Ctrl+C is for the collector, which stops the pool
    from .features import FeatureCollector
    fc = FeatureCollector(topology, **kwargs)
    # as the collector loop does (service.collector_gc): no full collections in the middle of a table
    gc.collect()
    gc.freeze()
    gc.set_threshold(100_000, 50, 100)
    approved: Dict[int, Any] = {}
    while True:
        try:
            msg = conn.recv()
        except (EOFError, OSError):
            return                                     # the collector is gone
        kind = msg[0]
        if kind == "stop":
            return
        if kind == "maps":
            _, fc.port_nb, fc.ip_host, fc.host_ip, fc._map_ver = msg
        elif kind == "approved":
            approved[msg[1]] = msg[2]
            for t in [t for t in approved if t <= msg[1] - _KEEP_TOKENS]:
                del approved[t]
        elif kind == "tables":
            try:
                items = [(s, OFTable(flows) if fmt == "of" else flows, t, misses, tail,
                          approved.get(tok) if tok is not None else None)
                         for s, fmt, flows, t, misses, tail, tok in msg[1]]
                conn.send(("ok", fc.flows_batch(items)))
            except BaseException:                       # reported to the collector, which raises it
                conn.send(("error", traceback.format_exc()))


class FlowPool:
    """K worker processes for the deferred flow tables (see the module doc)."""

    def __init__(self, topology, kwargs: Dict[str, Any], n_workers: int):
        ctx = mp.get_context("spawn")       # no fork of a process that may run the raw-writer thread
        self.n = max(1, int(n_workers))
        self.owner = {s: i % self.n for i, s in enumerate(topology.switches)}
        self.conns, self.procs = [], []
        for w in range(self.n):
            a, b = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(b, topology, kwargs), name="dtcg-flows-%d" % w, daemon=True)
            p.start()
            b.close()
            self.conns.append(a)
            self.procs.append(p)
        self._map_ver: List[Optional[int]] = [None] * self.n
        self._tokens: List[Tuple[int, Any]] = []
        self._next_token = 0
        self._sent: List[set] = [set() for _ in range(self.n)]

    def _token(self, approved: Any) -> Optional[int]:
        """Number of an approved set: the same object or an equal set keeps its number."""
        if approved is None:
            return None
        for t, obj in self._tokens:
            if obj is approved:
                return t
        for t, obj in self._tokens:
            if obj == approved and getattr(obj, "required", None) == getattr(approved, "required", None):
                return t
        t = self._next_token
        self._next_token += 1
        self._tokens = (self._tokens + [(t, approved)])[-_KEEP_TOKENS:]
        return t

    def run(self, items: List[tuple], maps: tuple) -> List[tuple]:
        """items: queued tables (switch, flows, request time, misses, misses_tail, approved set) in queue
        order; maps: (port -> neighbour, address -> host, host -> address, map version) of the collector.
        Returns the results (FeatureCollector.flows_batch) of the workers that got tables."""
        port_nb, ip_host, host_ip, ver = maps
        by_w: Dict[int, List[tuple]] = {}
        for s, flows, t, misses, tail, approved in items:
            w = self.owner[s]
            if self._map_ver[w] != ver:
                self.conns[w].send(("maps", port_nb, ip_host, host_ip, ver))
                self._map_ver[w] = ver
            tok = self._token(approved)
            if tok is not None and tok not in self._sent[w]:
                self.conns[w].send(("approved", tok, approved))
                self._sent[w] = {x for x in self._sent[w] if x > tok - _KEEP_TOKENS} | {tok}
            if isinstance(flows, OFTable):
                fmt, payload = "of", flows.b64          # decoded by the worker
            else:
                fmt, payload = "rows", flows
            by_w.setdefault(w, []).append((s, fmt, payload, t, misses, tail, tok))
        for w, its in by_w.items():
            self.conns[w].send(("tables", its))
        out = []
        for w in by_w:
            try:
                status, payload = self.conns[w].recv()
            except (EOFError, OSError) as exc:
                raise RuntimeError("flow worker %d is gone (%s)" % (w, exc)) from exc
            if status != "ok":
                raise RuntimeError("flow worker %d failed:\n%s" % (w, payload))
            out.append(payload)
        return out

    def close(self) -> None:
        for c in self.conns:
            try:
                c.send(("stop",))
            except (OSError, ValueError):
                pass
        for p in self.procs:
            p.join(timeout=5)
            if p.is_alive():
                p.terminate()
                p.join(timeout=5)
        for c in self.conns:
            c.close()
        self.conns, self.procs = [], []
