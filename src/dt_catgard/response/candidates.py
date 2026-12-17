"""Candidate rules for level-2 policy synthesis (section 2.4).

From the suspected attack in a ResponseContext the generator builds a moderate
list (≈10-40) of OpenFlow rules; a policy π is a subset of them. Which rules are
proposed per class is a modelling choice of this implementation (ASSUMPTION):
the dissertation states only that a rule is (match, action, priority, placement,
timeout) and that the twin evaluates subsets of candidates.

  * DDoS: drop and two meters on suspect → victim at the suspect's ingress, at
    the intermediate switches and at the victim's edge (spoofed sources are
    matched by the input port facing the previous hop); a per-destination-port
    meter at the victim's edge sized to the legitimate demand of the port.
  * Flow-table saturation: coarse wildcard drop / meter of the suspect source at
    its ingress (one entry replaces many micro-flow entries) and per-pair rules
    at the ingress.
  * Control-plane flood: drop / meters on the table-miss traffic of a port, in
    table 1 just above the table-miss entry (priority below the reactive entries,
    so established flows are not affected; cf. FloodGuard, FloodDefender, the
    per-port control-plane policing of OVN and Cisco DAI): for every port with
    table-miss traffic among the suspect aggregates and, for this class, for the
    port of every suspect host. Meter rates: fractions of the port's table-miss
    rate and, for the suspects' ports, the table-miss budget of a port
    TEMPLATE_MISS_METER_PPS and 0.3 of it; no meter exceeds the budget.
  * Policy violation: restore_policy (removes the unauthorised installed rules
    of a switch) and drop of the forbidden pair along its path.

Alternative actions on the same match get distinct priorities (drop above the
meters), so selecting two of them is not a hard conflict: the higher one acts.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from .context import FlowAggregate, ResponseContext, Rule
from .rules import PRIO_MISS_METER, PRIO_RESPONSE, RESTORE_POLICY, TEMPLATE_MISS_METER_PPS, is_spoofed, physical_source

# ASSUMPTION: meter rates as fractions of the targeted packet rate, port-meter headroom over the
# legitimate demand of the port, hard timeout of level-2 rules, and the suspicion threshold
METER_FRACTIONS = (0.1, 0.3)
PORT_METER_HEADROOM = 1.2
LEVEL2_HARD_TIMEOUT_S = 30.0
MAX_CANDIDATES = 40
MIN_SUSPICION = 0.5
COOKIE_BASE = 0xD7C60000          # ASSUMPTION: cookie namespace of DT-CATGARD rules


def generate_candidates(ctx: ResponseContext, max_candidates: int = MAX_CANDIDATES,
                        min_suspicion: float = MIN_SUSPICION) -> List[Rule]:
    """Candidate rules for the suspected attack of ``ctx`` (deduplicated, at most max_candidates).

    Rules are ordered by decreasing threat weight s·pkt_rate of what they target,
    so truncation keeps the rules against the heaviest suspect traffic.
    """
    switches = set(ctx.switches)
    suspect = _suspect_flows(ctx, min_suspicion)
    cls = ctx.attack_class
    out: List[Tuple[float, Rule]] = []

    def add(weight: float, sw: Optional[str], match: Dict, action: str, prio: int,
            rate: Optional[float] = None, note: str = "") -> None:
        if sw is not None and sw in switches:
            out.append((weight, Rule(switch=sw, match=dict(match), action=action, priority=prio,
                                     rate_limit_pps=rate, hard_timeout=LEVEL2_HARD_TIMEOUT_S,
                                     origin="candidate", note=note)))

    def drop_and_meters(w: float, sw: str, match: Dict, prio: int, pkt: float, note: str) -> None:
        add(w, sw, match, "drop", prio + len(METER_FRACTIONS), note=f"drop {note}")
        for k, frac in enumerate(METER_FRACTIONS):
            add(w, sw, match, "meter", prio + len(METER_FRACTIONS) - 1 - k, max(1.0, frac * pkt),
                note=f"meter {frac:g} {note}")

    # table-miss traffic (unknown destinations / spoofed micro-flows without a destination): per-port rules of
    # table 1 -- a drop at PRIO_MISS_METER and meters below it, the strictest highest (as drop_and_meters)
    miss: Dict[Tuple[str, str], Dict[str, Any]] = {}

    def port_entry(sw: str, port: str) -> Dict[str, Any]:
        return miss.setdefault((sw, port), dict(weight=0.0, rate=0.0, rates={}))

    for f in suspect:
        if f.dst is None:
            sw = f.ingress_switch or next((n for n in f.path if n in switches), None)
            if sw is not None:
                e = port_entry(sw, physical_source(f))
                e["weight"] += f.suspicion * f.pkt_rate
                e["rate"] += f.pkt_rate
    for (sw, port), e in miss.items():
        for frac in METER_FRACTIONS:
            rate = min(max(1.0, frac * e["rate"]), TEMPLATE_MISS_METER_PPS)
            e["rates"].setdefault(round(rate, 3), f"meter {frac:g} table-miss from {port}")
    if cls == "ControlPlaneFlood":
        # the port of every suspect, also when the twin sees no table-miss aggregate on it (the port and rule
        # counters may hide a flood of a few hundred packets/s under thousands of legitimate packets/s)
        for s in ctx.suspects:
            sw = _ingress(ctx, s)
            if sw is None:
                continue
            e = port_entry(sw, s)
            if e["weight"] <= 0.0:
                e["weight"] = sum(f.suspicion * f.pkt_rate for f in suspect if physical_source(f) == s)
            for share in (1.0, 0.3):
                rate = share * TEMPLATE_MISS_METER_PPS
                e["rates"].setdefault(round(rate, 3), f"meter {rate:g}/s table-miss from {s}")
    for (sw, port), e in miss.items():
        add(e["weight"], sw, {"in_port": port}, "drop", PRIO_MISS_METER, note=f"drop table-miss from {port}")
        for k, rate in enumerate(sorted(e["rates"])):
            add(e["weight"], sw, {"in_port": port}, "meter", PRIO_MISS_METER - 1 - k, rate, note=e["rates"][rate])

    for f in suspect:
        if f.dst is None:
            continue
        w = f.suspicion * f.pkt_rate
        hops = [(i, n) for i, n in enumerate(f.path) if n in switches and i > 0]
        if not hops:
            continue
        if cls == "FlowTableSaturation":
            i0, sw0 = hops[0]
            coarse = {"in_port": f.path[i0 - 1]} if is_spoofed(f) else {"src": f.src}
            src_rate = sum(g.pkt_rate for g in suspect if g.path and g.path[0] == f.path[0])
            drop_and_meters(w * 2.0, sw0, coarse, PRIO_RESPONSE + 10, src_rate, f"wildcard {coarse}")
            hops = hops[:1]
        for k, (i, sw) in enumerate(hops):
            pair = {"in_port": f.path[i - 1], "dst": f.dst} if is_spoofed(f) else {"src": f.src, "dst": f.dst}
            place = "ingress" if k == 0 else ("edge" if k == len(hops) - 1 else "transit")
            if cls == "PolicyViolation":
                add(w, sw, pair, "drop", PRIO_RESPONSE + 20, note=f"drop forbidden pair, {place}")
            else:
                drop_and_meters(w, sw, pair, PRIO_RESPONSE, f.pkt_rate, place)

    if cls == "DDoS":
        ports: Dict[Tuple[str, str, int], float] = {}
        for f in suspect:
            if f.dst is not None and f.dport is not None:
                key = (f.dst, f.proto, f.dport)
                ports[key] = ports.get(key, 0.0) + f.suspicion * f.pkt_rate
        for (dst, proto, dport), w in ports.items():
            legit = sum((1.0 - g.suspicion) * g.pkt_rate for g in ctx.flows
                        if g.dst == dst and g.proto == proto and g.dport == dport)
            edge = ctx.topology.attached_switch(dst) if dst in ctx.topology.index else None
            add(w, edge, {"dst": dst, "proto": proto, "dport": dport}, "meter", PRIO_RESPONSE + 5,
                max(1.0, PORT_METER_HEADROOM * legit), note="per-port meter at victim edge")

    if cls == "PolicyViolation":
        weight = 2.0 * max([w for w, _ in out] + [1.0])
        for sw in sorted({r.switch for r in ctx.installed_rules if not r.authorised}):
            add(weight, sw, {}, RESTORE_POLICY, 0, note=f"restore approved policy at {sw}")
    return _dedupe(out, max_candidates)


def _ingress(ctx: ResponseContext, host: str) -> Optional[str]:
    """Switch of a suspect host in the context (None if the host or its switch is unknown)."""
    try:
        sw = ctx.topology.attached_switch(host)
    except (KeyError, ValueError):
        return None
    return sw if sw in ctx.switches else None


def _suspect_flows(ctx: ResponseContext, min_suspicion: float) -> List[FlowAggregate]:
    """Aggregates the response targets, heaviest threat first.

    ASSUMPTION: aggregates with suspicion ≥ min_suspicion; if there are none, the
    aggregates of the named suspects, else the single most suspicious aggregate.
    """
    suspect = [f for f in ctx.flows if f.path and f.suspicion >= min_suspicion]
    if not suspect:
        named = [f for f in ctx.flows if f.path and physical_source(f) in ctx.suspects]
        suspect = named or sorted((f for f in ctx.flows if f.path), key=lambda f: -f.suspicion * f.pkt_rate)[:1]
    return sorted(suspect, key=lambda f: -f.suspicion * f.pkt_rate)


def _dedupe(scored: List[Tuple[float, Rule]], limit: int) -> List[Rule]:
    seen = set()
    rules: List[Rule] = []
    for _, r in sorted(scored, key=lambda t: -t[0]):
        key = (r.switch, tuple(sorted(r.match.items())), r.action, r.priority)
        if key in seen:
            continue
        seen.add(key)
        rules.append(r)
        if len(rules) >= limit:
            break
    for i, r in enumerate(rules):
        r.cookie = COOKIE_BASE + i
    return rules
