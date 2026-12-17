"""Data structures shared by the response module (sections 2.4-2.5).

A ResponseContext is what the digital twin knows at the moment a response is
needed: per-class risk, the suspected attack, the traffic aggregates it holds,
switch tables and link state. Policies are evaluated against this context
analytically, without touching the real network.

Fields marked "simulation only" carry ground truth from the synthetic generator
or from the stand scenario log; the online pipeline leaves them as None and the
response logic never reads them (they are used only to score experiments).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from ..topology import Topology


@dataclass
class FlowAggregate:
    src: str                       # source address: host name, or "spoofed" for spoofed sources
    dst: Optional[str]             # destination host; None = unknown destinations (table-miss traffic,
                                   # e.g. a control-plane flood: path = [source host, ingress switch])
    proto: str                     # "tcp" | "udp" | "icmp"
    dport: Optional[int]           # destination port, None = any
    pkt_rate: float                # packets per second
    byte_rate: float               # bytes per second
    path: List[str]                # node names from the source host to the destination host
    suspicion: float               # 0..1, estimated by the detector / twin
    ingress_switch: Optional[str] = None
    spoofed: bool = False
    is_attack: Optional[bool] = None       # simulation only
    attack_class: Optional[str] = None     # simulation only
    # Optional response-model inputs (added for the response module; defaults keep old behaviour)
    flow_entries: int = 0          # flow-table entries the aggregate's micro-flows hold at EACH switch of
                                   # its path (from flow-table dumps); 0 = not known / negligible
    via_rule: Optional[int] = None # cookie of an installed rule the aggregate exists because of (e.g. an
                                   # unauthorised ACL bypass or mirror rule): removing that rule removes it

    @property
    def bps(self) -> float:
        return 8.0 * self.byte_rate


@dataclass
class SwitchState:
    name: str
    tcam_capacity: int             # C_s^TCAM
    tcam_used: int                 # O_s


@dataclass
class LinkState:
    u: str
    v: str
    capacity_bps: float
    load_bps: float                # current load of the directed channel u -> v
    base_delay_ms: float


@dataclass
class Rule:
    """OpenFlow rule: match, action, priority, placement, timeouts (section 2.4)."""
    switch: str
    match: Dict[str, Any]          # keys among: src, dst, proto, dport, in_port
    action: str                    # "drop" | "meter" | "redirect" | "allow" | "restore_policy"
    priority: int
    rate_limit_pps: Optional[float] = None
    idle_timeout: float = 0.0
    hard_timeout: float = 0.0
    cookie: int = 0
    origin: str = "candidate"      # "installed" | "candidate" | "template"
    note: str = ""
    authorised: bool = True        # installed rules: False if not in the approved policy version held by
                                   # the twin (cf. feature version_divergence); restore_policy removes them


@dataclass
class ResponseContext:
    tick: int
    risks: Dict[str, float]        # R_k(t) of (2.12) for attack classes
    attack_class: str              # class with maximal risk, (2.13)
    victim: Optional[str]
    suspects: List[str]            # suspected source hosts
    flows: List[FlowAggregate]
    switches: Dict[str, SwitchState]
    links: List[LinkState]
    installed_rules: List[Rule]
    base_latency_ms: float         # L_base of (2.14)
    legit_demand_bps: float        # demand of legitimate traffic estimated by the twin
    topology: Topology
    policy_version: int = 0
    meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def total_risk(self) -> float:
        return max(self.risks.values()) if self.risks else 0.0
