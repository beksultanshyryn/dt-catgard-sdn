"""Telemetry message y_t (algorithm 1, step 3) and the tick record built from it.

A collector (synthetic generator or the stand collector) emits one message per
tick (Δ = 100 ms). Values are raw (un-normalised) and laid out by the schema:
node_values (N, 16) and edge_values (E, 9); NaN means "not measured in this
message". Applicability (e.g. controller CPU for a host) is handled by the twin.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .schema import N_EDGE_FEATURES, N_NODE_FEATURES, SCHEMA_VERSION


@dataclass
class TelemetryMessage:
    seq: int                     # sequence number assigned by the collector
    tick: int                    # tick the measurement refers to
    timestamp: float             # measurement time on the PTP clock, s
    received_at: float           # arrival time at the twin, s
    node_values: np.ndarray      # (N, 16) raw values, NaN = missing
    edge_values: np.ndarray      # (E, 9) raw values, NaN = missing
    schema_version: str = SCHEMA_VERSION
    topology_version: int = 0
    meta: dict = field(default_factory=dict)

    def validate_shape(self, n_nodes: int, n_edges: int) -> bool:
        return (
            self.node_values.shape == (n_nodes, N_NODE_FEATURES)
            and self.edge_values.shape == (n_edges, N_EDGE_FEATURES)
        )


@dataclass
class TickRecord:
    """State of the twin at the end of tick t: one graph G_t of the window W_t."""
    tick: int
    time: float
    node_x: np.ndarray       # (N, 16) raw values after validation, fill and smoothing (2.2)
    node_mask: np.ndarray    # (N, 16) 1 = value present, 0 = not applicable / missing
    edge_x: np.ndarray       # (E, 9)
    edge_mask: np.ndarray    # (E, 9)
    freshness: float         # (2.3)
    accepted: bool           # message for this tick accepted on time
    quarantined: bool = False
    status: Optional[str] = None
