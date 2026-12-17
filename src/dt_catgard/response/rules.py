"""OpenFlow rule semantics used by the response module (section 2.4).

A candidate rule is (match fields, action, priority, placement switch, timeout).
This module fixes how a rule matches a traffic aggregate held by the twin, when
two matches overlap or one covers the other, which pairs of rules conflict, and
the JSON form in which a rule is sent to the controller.

Header-space model: a match is a dict over the fields ``src``, ``dst``,
``proto``, ``dport`` and ``in_port``; an absent field is a wildcard. ``in_port``
is the name of the neighbour node the packets arrive from (the switch port that
faces it), so it also matches traffic with spoofed source addresses.
"""
from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Tuple

from .context import FlowAggregate, Rule

MATCH_FIELDS = ("src", "dst", "proto", "dport", "in_port")
FLOW_ACTIONS = ("drop", "meter", "redirect", "allow")
RESTORE_POLICY = "restore_policy"
ACTIONS = FLOW_ACTIONS + (RESTORE_POLICY,)
SPOOFED = "spoofed"

# ASSUMPTION: priority layout of the controller application (larger wins, as in
# OpenFlow). The dissertation gives no priorities; the stand's Ryu app must use
# the same layout (reactive forwarding entries at PRIO_REACTIVE).
PRIO_TABLE_MISS = 0      # table-miss entry -> Packet-In to the controller
PRIO_MISS_METER = 5      # rules meant to see table-miss traffic only (control-plane flood)
PRIO_REACTIVE = 10       # per-flow forwarding entries installed reactively by the controller
PRIO_RESPONSE = 1000     # base priority of synthesised (level-2) response rules
PRIO_TEMPLATE = 3000     # level-1 template rules
# ASSUMPTION: table-miss budget of one port under a control-plane flood, packets/s: the rate of the level-1
# meter and the cap of the level-2 meters on table-miss traffic (the switch forwards at most 500 Packet-In/s
# to the controller, shared by all its ports)
TEMPLATE_MISS_METER_PPS = 100.0

# JSON keys of a rule in the controller contract (POST {base}/dtcg/policy)
RULE_JSON_KEYS = ("switch", "match", "action", "priority", "rate_limit_pps", "idle_timeout",
                  "hard_timeout", "cookie")


def is_spoofed(flow: FlowAggregate) -> bool:
    return bool(flow.spoofed) or flow.src == SPOOFED


def is_established(flow: FlowAggregate) -> bool:
    """True if the aggregate is forwarded by reactive per-flow entries.

    ASSUMPTION: aggregates with spoofed sources or unknown destinations consist of
    table misses (every packet starts a new flow that goes to the controller);
    all other aggregates are forwarded by reactive entries of priority
    PRIO_REACTIVE, so a rule with a lower priority never sees them.
    """
    return flow.dst is not None and not is_spoofed(flow)


def physical_source(flow: FlowAggregate) -> str:
    """Host the packets physically come from (first node of the path)."""
    return flow.path[0] if flow.path else flow.src


def match_flow(rule: Rule, flow: FlowAggregate, in_port: Optional[str]) -> bool:
    """Does ``rule`` match the packets of ``flow`` arriving at ``rule.switch`` from ``in_port``?

    ASSUMPTION: a port-specific rule does not match an aggregate whose dport is
    None (mixed ports); a source-specific rule never matches spoofed packets.
    """
    if rule.priority < PRIO_REACTIVE and is_established(flow):
        return False
    for key, value in rule.match.items():
        if key == "src":
            if is_spoofed(flow) or flow.src != value:
                return False
        elif key == "dst":
            if flow.dst is None or flow.dst != value:
                return False
        elif key == "proto":
            if flow.proto != value:
                return False
        elif key == "dport":
            if flow.dport is None or flow.dport != value:
                return False
        elif key == "in_port":
            if in_port != value:
                return False
        else:
            raise ValueError(f"unknown match field {key!r}; expected one of {MATCH_FIELDS}")
    return True


def overlaps(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
    """Two matches overlap if they agree on every field both constrain."""
    return all(a[k] == b[k] for k in a.keys() & b.keys())


def covers(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
    """Match ``a`` covers match ``b``: every packet matched by ``b`` is matched by ``a``."""
    return all(k in b and b[k] == v for k, v in a.items())


def action_key(rule: Rule) -> Tuple[str, Optional[float]]:
    """Identity of a rule's action; meters with different rates are different actions."""
    return rule.action, (rule.rate_limit_pps if rule.action == "meter" else None)


def hard_conflict(a: Rule, b: Rule) -> bool:
    """Same switch, same priority, overlapping match, different action (constraint of (2.16)).

    OpenFlow leaves the winner of two such entries undefined, so a policy that
    creates one is not admissible.
    """
    if RESTORE_POLICY in (a.action, b.action) or a.switch != b.switch or a.priority != b.priority:
        return False
    return overlaps(a.match, b.match) and action_key(a) != action_key(b)


def soft_conflict(candidate: Rule, installed: Rule) -> bool:
    """Anomaly counted in Conflicts(π) of (2.17) (after Al-Shaer & Hamed's taxonomy).

    ASSUMPTION: a candidate conflicts softly with an installed rule at the same
    switch with an overlapping match if
      * the installed rule has a higher priority and covers the candidate
        (shadowing: the candidate can never act), or
      * the candidate has a higher priority and a different action (it overrides
        the installed policy on the overlapping traffic).
    """
    if RESTORE_POLICY in (candidate.action, installed.action) or candidate.switch != installed.switch:
        return False
    if not overlaps(candidate.match, installed.match):
        return False
    if installed.priority > candidate.priority:
        return covers(installed.match, candidate.match)
    if installed.priority < candidate.priority:
        return action_key(candidate) != action_key(installed)
    return False


def rule_to_json(rule: Rule) -> Dict[str, Any]:
    """Rule in the controller contract: switch, match, action, priority, rate_limit_pps,
    idle_timeout, hard_timeout, cookie."""
    return {
        "switch": rule.switch,
        "match": dict(rule.match),
        "action": rule.action,
        "priority": int(rule.priority),
        "rate_limit_pps": None if rule.rate_limit_pps is None else float(rule.rate_limit_pps),
        "idle_timeout": float(rule.idle_timeout),
        "hard_timeout": float(rule.hard_timeout),
        "cookie": int(rule.cookie),
    }
