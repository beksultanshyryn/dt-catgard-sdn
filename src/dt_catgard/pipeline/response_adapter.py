"""Glue between the online pipeline and the response module for replayed
synthetic runs: builds a ResponseContext from what the twin holds at a tick.

The twin knows traffic aggregates (from flow statistics), switch tables and link
loads. Suspicion of an aggregate is estimated without labels: the twin keeps an
exponentially weighted baseline of every aggregate's packet rate, updated only
on ticks the pipeline judged harmless (risk level 0, no anomaly), and
    suspicion_f = clip((rate_f − baseline_f) / rate_f, 0, 1)
so aggregates that did not exist in normal operation (e.g. spoofed sources)
get suspicion 1. ASSUMPTION: the dissertation does not say how the twin scores
individual flows; this is the simplest causal, label-free rule.
Ground-truth fields of FlowAggregate (is_attack, attack_class) are filled from
the simulation for scoring only; the response logic does not read them.
"""
from __future__ import annotations

from typing import Callable, Dict, Optional, Tuple

import numpy as np

from ..config import Config
from ..response.context import FlowAggregate, LinkState, ResponseContext, Rule, SwitchState
from ..schema import EdgeType
from ..topology import Topology


class AggregateBaseline:
    def __init__(self, alpha: float = 0.02):
        self.alpha = alpha
        self.base: Dict[Tuple, float] = {}

    @staticmethod
    def key(a: Dict) -> Tuple:
        return (a["src"] if not a.get("spoofed") else "spoofed", a["dst"], a["proto"])

    def update(self, aggregates) -> None:
        for a in aggregates:
            k = self.key(a)
            b = self.base.get(k)
            self.base[k] = a["pkt_rate"] if b is None else (1 - self.alpha) * b + self.alpha * a["pkt_rate"]

    def suspicion(self, a: Dict) -> float:
        b = self.base.get(self.key(a), 0.0)
        r = max(a["pkt_rate"], 1e-9)
        return float(np.clip((r - b) / r, 0.0, 1.0))


def snapshot_context(snap: Dict, topo: Topology, cfg: Config, assessment, baseline: AggregateBaseline,
                     policy_version: int = 0) -> ResponseContext:
    g = cfg.data.generator
    # unauthorised rules visible in the flow tables (policy-violation episodes); the twin can tell which
    # traffic matches them from the rule counters, so aggregates are linked to the rule by its cookie
    installed, pv_cookie = [], None
    for k, ep in enumerate(snap.get("episodes", [])):
        if ep["cls"] == "PolicyViolation":
            p = ep["params"]
            pv_cookie = 0xD7C60000 + k
            installed.append(Rule(switch=p["switch"], match={"src": p["attacker"], "dst": p["server"], "proto": "tcp"},
                                  action="allow", priority=60000, cookie=pv_cookie, origin="installed",
                                  note="not in the approved policy version", authorised=False))
    flows = []
    for a in snap["aggregates"]:
        if a["dst"] is None:
            path = [a["src"], topo.attached_switch(a["src"])]
        else:
            path = topo.path(a["src"], a["dst"])
        flows.append(FlowAggregate(
            src="spoofed" if a.get("spoofed") else a["src"], dst=a["dst"], proto=a["proto"],
            dport=a.get("dport"), pkt_rate=a["pkt_rate"], byte_rate=a["byte_rate"], path=path,
            suspicion=baseline.suspicion(a), ingress_switch=topo.attached_switch(a["src"]),
            spoofed=bool(a.get("spoofed")), is_attack=a.get("is_attack"), attack_class=a.get("attack_class"),
            # ASSUMPTION: a reactive micro-flow rule lives about one idle timeout
            flow_entries=int(round(a.get("new_flows_per_s", 0.0) * g.idle_timeout_s)),
            via_rule=pv_cookie if a.get("policy_rule") else None))
    switches = {s: SwitchState(s, g.tcam_capacity, int(round(snap["rules"][i]))) for i, s in enumerate(topo.switches)}
    links = []
    for e, (u, v, t, li) in enumerate(topo.directed):
        if t is EdgeType.DATA:
            link = topo.links[li]
            links.append(LinkState(u, v, link.capacity_bps, float(snap["link_bps"][e]), link.base_delay_ms))
    suspects = sorted({f.src for f in flows if f.suspicion > 0.5 and f.src not in ("spoofed",)})
    legit = sum(f.bps * (1.0 - f.suspicion) for f in flows)
    hops = [len(f.path) - 1 for f in flows if f.dst is not None]
    base_latency = float(np.mean(hops)) * 0.75 if hops else 1.0
    return ResponseContext(tick=snap["tick"], risks=dict(assessment.risks), attack_class=assessment.top_class,
                           victim=assessment.victim, suspects=suspects, flows=flows, switches=switches, links=links,
                           installed_rules=installed, base_latency_ms=base_latency, legit_demand_bps=legit,
                           topology=topo, policy_version=policy_version)


def make_responder(cfg: Config, topo: Topology, run) -> Tuple[Optional[Callable], Optional[Callable]]:
    """(responder, context_builder) for OnlinePipeline; (None, None) if the response module is missing."""
    try:
        from ..response import ResponseEngine
        from ..response.adapter import DryRunAdapter
    except ImportError:
        return None, None
    engine = ResponseEngine(cfg.response, DryRunAdapter(), seed=cfg.seed, theta_on=cfg.risk.theta_r)
    baseline = AggregateBaseline()
    snaps = run.snapshots
    keys = np.array(sorted(snaps))
    state = dict(last_level0_tick=-1)

    def builder(tick: int, assessment):
        i = np.searchsorted(keys, tick, side="right") - 1
        if i < 0:
            return None
        return snapshot_context(snaps[int(keys[i])], topo, cfg, assessment, baseline)

    def responder(ctx, level, now):
        # (2.18): a policy is held at least dwell_s; no new synthesis while it is held
        last = state.get("last_call")
        if last is not None and now - last < cfg.response.dwell_s:
            return dict(applied=False, reason="policy held (2.18)", n_rules=0, synthesis_ms=None, feasible=None)
        state["last_call"] = now
        d = engine.respond(ctx, level, now)
        rules = getattr(d, "rules", []) or []
        return dict(applied=bool(getattr(d, "applied", False)), reason=getattr(d, "reason", ""),
                    note=getattr(d, "note", ""), n_rules=len(rules), synthesis_ms=getattr(d, "synthesis_ms", None),
                    feasible=getattr(d, "feasible", None))

    # baseline update hook: called by the demo loop through the builder's closure on harmless ticks
    def update_baseline(tick: int):
        i = np.searchsorted(keys, tick, side="right") - 1
        if i >= 0 and int(keys[i]) != state["last_level0_tick"]:
            baseline.update(snaps[int(keys[i])]["aggregates"])
            state["last_level0_tick"] = int(keys[i])

    builder.update_baseline = update_baseline  # type: ignore[attr-defined]
    responder.observe = engine.observe_risk     # type: ignore[attr-defined]
    responder.engine = engine                   # type: ignore[attr-defined]
    return responder, builder
