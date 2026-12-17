"""Synthetic response contexts (until twin state from the stand is available).

`make_context(topology, attack_class, rng)` builds a plausible ResponseContext:
normal background aggregates between host pairs (low suspicion), attack
aggregates (high suspicion, is_attack=True), some legitimate flows to the
victim, switch TCAM usage, link loads consistent with the aggregates and a few
installed rules. Every parameter is drawn from a wide a-priori range with the
seeded generator; none is calibrated to a target result (ASSUMPTION: ranges
follow the synthetic generator of data/synthetic.py where it has one).
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional

import numpy as np

from ..schema import CLASSES
from ..topology import Topology
from .context import FlowAggregate, LinkState, ResponseContext, Rule, SwitchState
from .rules import PRIO_REACTIVE, PRIO_RESPONSE, SPOOFED

ATTACK_CLASSES = CLASSES[1:]
TCAM_CAPACITY = 20000        # same default as GeneratorCfg.tcam_capacity (OVS flow_limit)
IDLE_TIMEOUT_S = 10.0        # same default as GeneratorCfg.idle_timeout_s


def _logu(rng: np.random.Generator, lo: float, hi: float) -> float:
    return float(math.exp(rng.uniform(math.log(lo), math.log(hi))))


def _suspicion(rng: np.random.Generator, attack: bool) -> float:
    # ASSUMPTION: detector evidence per aggregate -- attacks mostly high, normal traffic mostly low,
    # with overlap (imperfect detector)
    return float(rng.beta(6.0, 1.5) if attack else rng.beta(1.2, 8.0))


def make_context(topology: Topology, attack_class: str, rng: np.random.Generator,
                 risk_level: Optional[float] = None, tick: int = 0,
                 tcam_capacity: int = TCAM_CAPACITY) -> ResponseContext:
    """Plausible twin state during an attack of ``attack_class`` on ``topology``."""
    if attack_class not in ATTACK_CLASSES:
        raise ValueError(f"attack_class must be one of {ATTACK_CLASSES}")
    hosts = topology.hosts
    servers = hosts[-2:]                              # ASSUMPTION: as the generator, last two hosts are servers
    clients = [h for h in hosts if h not in servers]
    flows: List[FlowAggregate] = []

    def agg(src: str, dst: Optional[str], proto: str, dport: Optional[int], pkt: float, size: float,
            attack: bool, spoofed: bool = False, entries: int = 0, via: Optional[int] = None,
            phys_src: Optional[str] = None) -> FlowAggregate:
        origin = phys_src or src
        sw = topology.attached_switch(origin)
        path = topology.path(origin, dst) if dst is not None else [origin, sw]
        f = FlowAggregate(src=src, dst=dst, proto=proto, dport=dport, pkt_rate=pkt, byte_rate=pkt * size,
                          path=list(path), suspicion=_suspicion(rng, attack), ingress_switch=sw,
                          spoofed=spoofed, is_attack=attack, attack_class=attack_class if attack else None,
                          flow_entries=int(entries), via_rule=via)
        flows.append(f)
        return f

    # ---- normal background between host pairs (ASSUMPTION: ranges of the synthetic generator)
    for s in hosts:
        for d in hosts:
            if s == d or rng.random() < 0.35:
                continue
            to_server = d in servers
            pkt = _logu(rng, 20.0, 600.0) * (3.0 if to_server else 1.0)
            size = float(rng.uniform(700.0, 1400.0) if s in servers else rng.uniform(120.0, 900.0))
            dport = int(rng.choice([80, 443, 22])) if to_server else None
            new_flows = pkt / _logu(rng, 20.0, 200.0)
            agg(s, d, "tcp", dport, pkt, size, False, entries=int(2 * new_flows * IDLE_TIMEOUT_S))

    # ---- the attack
    installed: List[Rule] = []
    victim: Optional[str] = None
    suspects: List[str] = []
    if attack_class == "DDoS":
        k = int(rng.choice([1, 2, 3], p=[0.5, 0.3, 0.2]))
        suspects = [str(h) for h in rng.choice(clients, size=k, replace=False)]
        victim = str(rng.choice(servers))
        sub = str(rng.choice(["syn_spoof", "syn", "udp", "icmp"], p=[0.4, 0.2, 0.25, 0.15]))
        size = {"syn_spoof": 60.0, "syn": 60.0, "udp": float(rng.uniform(64, 1024)),
                "icmp": float(rng.uniform(64, 512))}[sub]
        proto = {"syn_spoof": "tcp", "syn": "tcp", "udp": "udp", "icmp": "icmp"}[sub]
        dport = 80 if proto == "tcp" else None
        for a in suspects:
            rate = _logu(rng, 3e3, 4e4)
            spoof = sub == "syn_spoof"
            agg(SPOOFED if spoof else a, victim, proto, dport, rate, size, True, spoofed=spoof,
                entries=int(rate * IDLE_TIMEOUT_S * 0.01) if spoof else 0, phys_src=a)
        for c in clients:                              # legitimate clients of the victim
            if c not in suspects and rng.random() < 0.7:
                agg(c, victim, "tcp", 80, _logu(rng, 50.0, 800.0), float(rng.uniform(200, 900)), False,
                    entries=int(rng.uniform(20, 200)))
    elif attack_class == "FlowTableSaturation":
        a = str(rng.choice(clients))
        suspects = [a]
        new_flows = _logu(rng, 300.0, 3000.0)
        dsts = [h for h in hosts if h != a]
        victim = str(rng.choice(servers))
        for d in dsts:
            per = new_flows * 1.5 / len(dsts)
            agg(a, d, "udp", None, per, float(rng.uniform(64, 200)), True,
                entries=int(2 * per / 1.5 * IDLE_TIMEOUT_S))
    elif attack_class == "ControlPlaneFlood":
        a = str(rng.choice(clients))
        suspects = [a]
        spoof = bool(rng.random() < 0.5)
        agg(SPOOFED if spoof else a, None, "udp", None, _logu(rng, 800.0, 1e4), float(rng.uniform(64, 128)), True,
            spoofed=spoof, phys_src=a)
    else:  # PolicyViolation: unauthorised high-priority rule (ACL bypass or mirror) at the server's switch
        a = str(rng.choice(clients))
        suspects = [a]
        victim = str(rng.choice(servers))
        sw = topology.attached_switch(victim)
        cookie = 0xBAD0000 + int(rng.integers(0, 0xFFFF))
        prio = PRIO_RESPONSE + int(rng.integers(100, 1000))
        installed.append(Rule(switch=sw, match={"src": a, "dst": victim}, action="allow", priority=prio,
                              cookie=cookie, origin="installed", authorised=False, note="unauthorised ACL bypass"))
        if rng.random() < 0.5:                         # same-priority overlapping rule -> priority conflict
            installed.append(Rule(switch=sw, match={"dst": victim}, action="drop", priority=prio,
                                  cookie=cookie + 1, origin="installed", authorised=True,
                                  note="approved ACL"))
        agg(a, victim, "tcp", 22, _logu(rng, 20.0, 200.0), 80.0, True, via=cookie)
        agg(victim, a, "tcp", None, _logu(rng, 200.0, 3000.0), 1400.0, True, via=cookie)

    # ---- installed approved rules: ASSUMPTION a few proactive ACL / forwarding entries per switch
    for s in topology.switches:
        for _ in range(int(rng.integers(1, 4))):
            h = str(rng.choice(hosts))
            installed.append(Rule(switch=s, match={"dst": h, "proto": "tcp"}, action="allow",
                                  priority=PRIO_REACTIVE + int(rng.integers(1, 50)), origin="installed",
                                  cookie=int(rng.integers(1, 1 << 20))))

    # ---- switches: TCAM = approved rules + reactive entries of the aggregates crossing them
    entries: Dict[str, float] = {s: float(rng.integers(10, 31)) for s in topology.switches}
    for f in flows:
        for n in f.path:
            if n in entries:
                entries[n] += f.flow_entries
    for r in installed:
        entries[r.switch] = entries.get(r.switch, 0.0) + 1.0
    switches = {s: SwitchState(s, tcam_capacity, int(min(tcam_capacity, round(v)))) for s, v in entries.items()}

    # ---- links: load consistent with the aggregates (both directions of every data link)
    load: Dict[tuple, float] = {}
    for f in flows:
        for u, v in zip(f.path[:-1], f.path[1:]):
            load[(u, v)] = load.get((u, v), 0.0) + f.bps
    links = []
    for l in topology.links:
        if l.type.value != "data":
            continue
        for u, v in ((l.u, l.v), (l.v, l.u)):
            links.append(LinkState(u, v, l.capacity_bps, load.get((u, v), 0.0), l.base_delay_ms))

    # ---- twin quantities: L_base (legit-weighted propagation delay) and legitimate demand
    delay = {(l.u, l.v): l.base_delay_ms for l in links}
    legit = np.array([(1.0 - f.suspicion) * f.bps for f in flows])
    path_ms = np.array([sum(delay[(u, v)] for u, v in zip(f.path[:-1], f.path[1:])) for f in flows])
    base_latency = float(path_ms @ legit / legit.sum()) if legit.sum() > 0 else float(path_ms.mean())
    # ASSUMPTION: risk of the attack class in [θ_R, 1] (or the given level), other classes lower
    r_main = float(risk_level if risk_level is not None else rng.uniform(0.4, 1.0))
    risks = {c: (r_main if c == attack_class else float(rng.uniform(0.0, 0.5 * r_main))) for c in ATTACK_CLASSES}
    return ResponseContext(tick=tick, risks=risks, attack_class=attack_class, victim=victim, suspects=suspects,
                           flows=flows, switches=switches, links=links, installed_rules=installed,
                           base_latency_ms=base_latency, legit_demand_bps=float(legit.sum()), topology=topology,
                           meta={"source": "scenarios.make_context"})
