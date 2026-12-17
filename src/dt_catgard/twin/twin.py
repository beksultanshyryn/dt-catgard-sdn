"""Digital twin of the SDN (section 2.2, algorithm 1 step 3).

The twin keeps an ordered state vector and the topology graph (not packets).
Every tick it
  1. checks incoming telemetry messages y_t: schema, sequence number, PTP
     timestamp (deviation > 1 ms -> quarantine), freshness;
  2. updates the state: traffic features X are taken as measured, twin-state
     features Z are smoothed by (2.2)
         S_t = α·F(S_{t-1}, y_t) + (1 − α)·S_{t-1},   F(S, y) = y (new measurement);
  3. fills a missing value with the last one for at most two ticks, then masks it;
  4. computes freshness (2.3): Freshness_t = exp(−max(0, t − t_last)/κ),
     where t is the end of the current tick and t_last the measurement time of
     the last accepted message.

Not-applicable cells (e.g. controller CPU for a host) are 0 with mask 0, so the
model never confuses them with an average value.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, List, Optional

import numpy as np

from ..config import TwinCfg
from ..schema import (EDGE_FEATURES, NODE_FEATURES, SCHEMA_VERSION, Kind, edge_applicability,
                      node_applicability)
from ..telemetry import TelemetryMessage, TickRecord
from ..topology import Topology


@dataclass
class TwinStats:
    accepted: int = 0
    quarantined: int = 0
    rejected_schema: int = 0
    rejected_sequence: int = 0
    late: int = 0
    missing_ticks: int = 0


class DigitalTwin:
    def __init__(self, topology: Topology, cfg: TwinCfg, tick_s: float = 0.1, t0: float = 0.0):
        self.topology = topology
        self.cfg = cfg
        self.tick_s = tick_s
        self.t0 = t0
        n, e = topology.n_nodes, topology.n_edges
        self.node_app = node_applicability(topology.roles)
        self.edge_app = edge_applicability(topology.edge_types)
        self.node_is_z = np.array([f.kind is Kind.Z for f in NODE_FEATURES])[None, :].repeat(n, 0)
        self.edge_is_z = np.array([f.kind is Kind.Z for f in EDGE_FEATURES])[None, :].repeat(e, 0)
        self.node_state = np.zeros((n, len(NODE_FEATURES)))
        self.edge_state = np.zeros((e, len(EDGE_FEATURES)))
        self.node_have = np.zeros_like(self.node_state, dtype=bool)
        self.edge_have = np.zeros_like(self.edge_state, dtype=bool)
        big = np.iinfo(np.int32).max
        self.node_age = np.full(self.node_state.shape, big, dtype=np.int64)  # ticks since last measurement
        self.edge_age = np.full(self.edge_state.shape, big, dtype=np.int64)
        self.last_seq = -1
        self.last_tick = -1
        self.t_last: Optional[float] = None
        self.stats = TwinStats()

    # ------------------------------------------------------------- helpers
    def tick_end(self, tick: int) -> float:
        return self.t0 + (tick + 1) * self.tick_s

    @property
    def initialised(self) -> bool:
        """Initial state formed: every applicable feature measured at least once (section 3.1)."""
        return bool(np.all(self.node_have[self.node_app]) and np.all(self.edge_have[self.edge_app]))

    def freshness(self, tick: int) -> float:
        if self.t_last is None:
            return 0.0
        lag = max(0.0, self.tick_end(tick) - self.t_last)
        return math.exp(-lag / self.cfg.kappa_s)

    def check(self, msg: TelemetryMessage) -> str:
        """Validation of a telemetry message; returns "ok" or the reason of rejection."""
        if msg.schema_version != SCHEMA_VERSION or not msg.validate_shape(self.topology.n_nodes, self.topology.n_edges):
            return "schema"
        if np.isinf(msg.node_values).any() or np.isinf(msg.edge_values).any():
            return "schema"
        if msg.seq <= self.last_seq or msg.tick <= self.last_tick:
            return "sequence"
        expected = self.tick_end(msg.tick)
        if abs(msg.timestamp - expected) * 1000.0 > self.cfg.max_skew_ms:
            return "quarantine"
        return "ok"

    # --------------------------------------------------------------- update
    def _apply(self, msg: TelemetryMessage) -> None:
        a = self.cfg.alpha
        for values, state, have, age, is_z, app in (
            (msg.node_values, self.node_state, self.node_have, self.node_age, self.node_is_z, self.node_app),
            (msg.edge_values, self.edge_state, self.edge_have, self.edge_age, self.edge_is_z, self.edge_app),
        ):
            measured = ~np.isnan(values) & app
            v = np.where(measured, values, 0.0)
            smooth = measured & is_z & have          # (2.2) for twin-state features with history
            direct = measured & ~smooth              # traffic features, or first measurement
            state[smooth] = a * v[smooth] + (1.0 - a) * state[smooth]
            state[direct] = v[direct]
            have |= measured
            age[measured] = 0

    def step(self, tick: int, messages: Iterable[TelemetryMessage] = ()) -> TickRecord:
        """Process the messages that arrived by the decision deadline of `tick`."""
        accepted = False
        quarantined = False
        status = "missing"
        deadline = self.tick_end(tick) + self.cfg.deadline_ms / 1000.0
        # ages grow by one tick; measured cells are reset in _apply
        self.node_age += 1
        self.edge_age += 1
        for msg in sorted(messages, key=lambda m: m.seq):
            if msg.received_at > deadline or msg.tick > tick:
                self.stats.late += 1
                continue
            reason = self.check(msg)
            if reason == "ok":
                self._apply(msg)
                self.last_seq = msg.seq
                self.last_tick = msg.tick
                self.t_last = msg.timestamp
                self.stats.accepted += 1
                accepted = accepted or msg.tick == tick
                status = "ok" if msg.tick == tick else "stale"
            elif reason == "quarantine":
                self.last_seq = max(self.last_seq, msg.seq)
                quarantined = True
                status = "quarantine"
                self.stats.quarantined += 1
            elif reason == "schema":
                self.stats.rejected_schema += 1
            else:
                self.stats.rejected_sequence += 1
        if not accepted:
            self.stats.missing_ticks += 1
        fill = self.cfg.max_fill_ticks
        node_mask = self.node_app & self.node_have & (self.node_age <= fill)
        edge_mask = self.edge_app & self.edge_have & (self.edge_age <= fill)
        return TickRecord(
            tick=tick,
            time=self.tick_end(tick),
            node_x=np.where(node_mask, self.node_state, 0.0),
            node_mask=node_mask,
            edge_x=np.where(edge_mask, self.edge_state, 0.0),
            edge_mask=edge_mask,
            freshness=self.freshness(tick),
            accepted=accepted,
            quarantined=quarantined,
            status=status,
        )


def run_twin(topology: Topology, cfg: TwinCfg, messages: List[TelemetryMessage], n_ticks: int,
             tick_s: float = 0.1, t0: float = 0.0) -> List[TickRecord]:
    """Replay a recorded message stream through a fresh twin (offline dataset building).

    A message is offered to the twin at the first tick whose decision deadline is not
    earlier than its arrival time, which reproduces what the online twin would have seen.
    """
    twin = DigitalTwin(topology, cfg, tick_s=tick_s, t0=t0)
    by_tick: List[List[TelemetryMessage]] = [[] for _ in range(n_ticks)]
    deadline_s = cfg.deadline_ms / 1000.0
    for m in messages:
        k = int(math.ceil((m.received_at - t0 - deadline_s) / tick_s - 1.0 - 1e-9))
        k = max(k, m.tick)
        if 0 <= k < n_ticks:
            by_tick[k].append(m)
    return [twin.step(t, by_tick[t]) for t in range(n_ticks)]
