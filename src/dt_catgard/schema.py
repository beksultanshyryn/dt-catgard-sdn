"""Feature schema of DT-CATGARD (table 2.2 of the dissertation).

The 25 features of table 2.2 are laid out as 16 node features and 9 edge
features (see the note "Ответ_комиссии_тензор_на_входе"). The composition and
order are fixed before training and are identical for every tick and every
attack (section 2.7): the model is tied to column positions, so a feature that
does not apply to an element is written as 0 with mask 0, never dropped.

Kinds:
    X -- traffic features computed from flow data;
    Z -- digital-twin state (controller, switches, topology, policy).

Groups (table 2.2): Flow 7, Distribution 4, Control 4, Switch 3, Topology 4,
Policy 3 -> 25.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import FrozenSet, Tuple

import numpy as np

SCHEMA_VERSION = "dtcg-features-1.0"


class Group(str, Enum):
    FLOW = "flow"
    DISTRIBUTION = "distribution"
    CONTROL = "control"
    SWITCH = "switch"
    TOPOLOGY = "topology"
    POLICY = "policy"


class Kind(str, Enum):
    X = "x"  # traffic
    Z = "z"  # digital-twin state


class Role(str, Enum):
    CONTROLLER = "controller"
    SWITCH = "switch"
    HOST = "host"


class EdgeType(str, Enum):
    DATA = "data"
    CONTROL = "control"


@dataclass(frozen=True)
class Feature:
    name: str
    group: Group
    kind: Kind
    unit: str
    applies_to: FrozenSet[str]
    heavy_tailed: bool
    description: str


def _f(name, group, kind, unit, applies_to, heavy, description) -> Feature:
    return Feature(name, group, kind, unit, frozenset(a.value for a in applies_to), heavy, description)


_ALL_ROLES = (Role.CONTROLLER, Role.SWITCH, Role.HOST)

NODE_FEATURES: Tuple[Feature, ...] = (
    # Distribution (X): per node, per tick (100 ms)
    _f("src_entropy", Group.DISTRIBUTION, Kind.X, "bit", (Role.SWITCH, Role.HOST), False,
       "Shannon entropy H = -sum p_a log2 p_a of source addresses of packets arriving at the node"),
    _f("dst_entropy", Group.DISTRIBUTION, Kind.X, "bit", (Role.SWITCH, Role.HOST), False,
       "Shannon entropy of destination addresses of outgoing packets (switch: all transit packets)"),
    _f("new_flow_share", Group.DISTRIBUTION, Kind.X, "1", (Role.SWITCH, Role.HOST), False,
       "flows (5-tuples) first seen in the tick divided by all flows observed in the tick"),
    _f("failed_handshake_share", Group.DISTRIBUTION, Kind.X, "1", (Role.SWITCH, Role.HOST), False,
       "share of TCP connections started in the tick (SYN) that did not complete; 0 if no SYN"),
    # Control (Z): controller only
    _f("packet_in_rate", Group.CONTROL, Kind.Z, "msg/s", (Role.CONTROLLER,), True,
       "OpenFlow Packet-In messages received by the controller"),
    _f("flow_mod_rate", Group.CONTROL, Kind.Z, "msg/s", (Role.CONTROLLER,), True,
       "OpenFlow Flow-Mod messages sent by the controller"),
    _f("cpu_util", Group.CONTROL, Kind.Z, "%", (Role.CONTROLLER,), False,
       "controller process CPU utilisation"),
    _f("mem_util", Group.CONTROL, Kind.Z, "%", (Role.CONTROLLER,), False,
       "controller process memory utilisation"),
    # Switch (Z)
    _f("queue_occupancy", Group.SWITCH, Kind.Z, "pkt", (Role.SWITCH,), True,
       "maximum egress queue occupancy over ports"),
    _f("buffer_overflows", Group.SWITCH, Kind.Z, "pkt/s", (Role.SWITCH,), True,
       "packets dropped because of buffer overflow"),
    _f("tcam_util", Group.SWITCH, Kind.Z, "1", (Role.SWITCH,), False,
       "occupied flow-table (TCAM) entries divided by capacity"),
    # Topology (Z), node part
    _f("degree", Group.TOPOLOGY, Kind.Z, "1", _ALL_ROLES, False,
       "number of links of the node (control links included)"),
    _f("betweenness", Group.TOPOLOGY, Kind.Z, "1", (Role.SWITCH, Role.HOST), False,
       "normalised betweenness centrality in the data-plane graph"),
    # Policy (Z)
    _f("rule_age", Group.POLICY, Kind.Z, "s", (Role.SWITCH,), True,
       "mean age of installed flow rules"),
    _f("priority_conflicts", Group.POLICY, Kind.Z, "1", (Role.SWITCH,), True,
       "number of overlapping rules with the same priority and different actions"),
    _f("version_divergence", Group.POLICY, Kind.Z, "1", (Role.SWITCH,), False,
       "share of installed rules that are not in the approved policy version held by the twin"),
)

EDGE_FEATURES: Tuple[Feature, ...] = (
    # Flow (X): statistics of flows carried by the directed channel u -> v
    _f("flow_duration", Group.FLOW, Kind.X, "s", (EdgeType.DATA,), True,
       "mean duration (age) of active flows on the channel"),
    _f("packets_per_flow", Group.FLOW, Kind.X, "pkt", (EdgeType.DATA,), True,
       "mean number of packets per active flow"),
    _f("bytes_per_flow", Group.FLOW, Kind.X, "B", (EdgeType.DATA,), True,
       "mean number of bytes per active flow"),
    _f("packet_rate", Group.FLOW, Kind.X, "pkt/s", (EdgeType.DATA, EdgeType.CONTROL), True,
       "packet intensity (control channel: OpenFlow messages)"),
    _f("byte_rate", Group.FLOW, Kind.X, "B/s", (EdgeType.DATA, EdgeType.CONTROL), True,
       "byte intensity (control channel: OpenFlow bytes)"),
    _f("iat_mean", Group.FLOW, Kind.X, "s", (EdgeType.DATA,), True,
       "mean packet inter-arrival time"),
    _f("iat_var", Group.FLOW, Kind.X, "s^2", (EdgeType.DATA,), True,
       "variance of packet inter-arrival time"),
    # Topology (Z), edge part
    _f("path_stretch", Group.TOPOLOGY, Kind.Z, "1", (EdgeType.DATA,), False,
       "flow-weighted ratio of the used path length to the shortest path length"),
    _f("delay_residual", Group.TOPOLOGY, Kind.Z, "ms", (EdgeType.DATA, EdgeType.CONTROL), True,
       "measured channel delay minus its baseline (control channel: OpenFlow round trip)"),
)

N_NODE_FEATURES = len(NODE_FEATURES)  # 16
N_EDGE_FEATURES = len(EDGE_FEATURES)  # 9
N_FEATURES = N_NODE_FEATURES + N_EDGE_FEATURES  # 25

NODE_FEATURE_NAMES = tuple(f.name for f in NODE_FEATURES)
EDGE_FEATURE_NAMES = tuple(f.name for f in EDGE_FEATURES)
NODE_INDEX = {f.name: i for i, f in enumerate(NODE_FEATURES)}
EDGE_INDEX = {f.name: i for i, f in enumerate(EDGE_FEATURES)}

# Positions of traffic (X) and twin-state (Z) columns, used by the forecast head (2.8)
NODE_X_IDX = np.array([i for i, f in enumerate(NODE_FEATURES) if f.kind is Kind.X], dtype=np.int64)
NODE_Z_IDX = np.array([i for i, f in enumerate(NODE_FEATURES) if f.kind is Kind.Z], dtype=np.int64)
EDGE_X_IDX = np.array([i for i, f in enumerate(EDGE_FEATURES) if f.kind is Kind.X], dtype=np.int64)
EDGE_Z_IDX = np.array([i for i, f in enumerate(EDGE_FEATURES) if f.kind is Kind.Z], dtype=np.int64)

# "Flow-only" columns used by the baseline models (groups Flow and Distribution, 11 of 25)
FLOW_ONLY_GROUPS = (Group.FLOW, Group.DISTRIBUTION)
NODE_FLOW_ONLY_IDX = np.array([i for i, f in enumerate(NODE_FEATURES) if f.group in FLOW_ONLY_GROUPS], dtype=np.int64)
EDGE_FLOW_ONLY_IDX = np.array([i for i, f in enumerate(EDGE_FEATURES) if f.group in FLOW_ONLY_GROUPS], dtype=np.int64)

NODE_HEAVY_TAILED = np.array([f.heavy_tailed for f in NODE_FEATURES])
EDGE_HEAVY_TAILED = np.array([f.heavy_tailed for f in EDGE_FEATURES])

# Classes (fig. 2.6). Index 0 is the normal class.
CLASSES = ("Normal", "DDoS", "FlowTableSaturation", "ControlPlaneFlood", "PolicyViolation")
CLASS_DISPLAY = {
    "Normal": "Normal",
    "DDoS": "DDoS",
    "FlowTableSaturation": "Flow-table saturation",
    "ControlPlaneFlood": "Control-plane flood",
    "PolicyViolation": "Policy violation",
}
N_CLASSES = len(CLASSES)
# Attack kinds of the testbed scenarios ("Class:kind", stand/mininet/attacks.py, attack set v2); index 0
# = no attack. A data set stores the kind of every tick (TickDataset.variant) for evaluations that leave
# one kind out of training. Append only: the indices are stored in data sets.
VARIANTS = ("Normal",
            "DDoS:syn", "DDoS:syn_spoof", "DDoS:udp", "DDoS:udp_fixed", "DDoS:icmp", "DDoS:http_flood",
            "DDoS:slow_http", "DDoS:pulse", "DDoS:reflection",
            "FlowTableSaturation:burst", "FlowTableSaturation:keepalive",
            "ControlPlaneFlood:unknown_dst", "ControlPlaneFlood:arp",
            "PolicyViolation:acl_bypass", "PolicyViolation:rewrite_tunnel", "PolicyViolation:acl_tamper",
            "PolicyViolation:mirror", "PolicyViolation:hijack", "PolicyViolation:blackhole")
V1_DEFAULT_KIND = {"FlowTableSaturation": "burst", "ControlPlaneFlood": "unknown_dst",
                   "PolicyViolation": "acl_bypass"}
NORMAL = 0


def group_counts() -> dict:
    """Number of features per group of table 2.2 (must be 7/4/4/3/4/3)."""
    counts = {g.value: 0 for g in Group}
    for f in NODE_FEATURES + EDGE_FEATURES:
        counts[f.group.value] += 1
    return counts


def node_applicability(roles) -> np.ndarray:
    """Boolean matrix (N, 16): does feature j apply to node i (by role)."""
    roles = [r.value if isinstance(r, Role) else r for r in roles]
    return np.array([[r in f.applies_to for f in NODE_FEATURES] for r in roles], dtype=bool)


def edge_applicability(edge_types) -> np.ndarray:
    """Boolean matrix (E, 9): does feature j apply to edge e (by edge type)."""
    types = [t.value if isinstance(t, EdgeType) else t for t in edge_types]
    return np.array([[t in f.applies_to for f in EDGE_FEATURES] for t in types], dtype=bool)


assert N_NODE_FEATURES == 16 and N_EDGE_FEATURES == 9, "table 2.2 layout must be 16 + 9"
