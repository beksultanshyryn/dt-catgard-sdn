"""Tests of the twin-side policy evaluator ((2.14)-(2.16)), candidates and rule semantics."""
from __future__ import annotations

import numpy as np
import pytest

from dt_catgard.config import ResponseCfg
from dt_catgard.response.candidates import generate_candidates
from dt_catgard.response.context import FlowAggregate, LinkState, ResponseContext, Rule, SwitchState
from dt_catgard.response.evaluator import PolicyEvaluator, evaluate_ground_truth
from dt_catgard.response.rules import hard_conflict, match_flow, rule_to_json, soft_conflict
from dt_catgard.response.scenarios import ATTACK_CLASSES, make_context
from dt_catgard.topology import Topology

CFG = ResponseCfg()


def _ctx(tcam_used=100, capacity=1000, installed=None, attack_pps=20000.0, attack_s=0.95, legit_pps=500.0):
    """h1 attacks h5; h3 sends legitimate traffic to h5; all on fig. 3.1."""
    topo = Topology.fig3_1()
    attack = FlowAggregate("h1", "h5", "udp", None, attack_pps, attack_pps * 500.0, topo.path("h1", "h5"),
                           attack_s, ingress_switch="s1", is_attack=True, flow_entries=0)
    legit = FlowAggregate("h3", "h5", "tcp", 80, legit_pps, legit_pps * 800.0, topo.path("h3", "h5"), 0.05,
                          ingress_switch="s2", is_attack=False, flow_entries=10)
    flows = [attack, legit]
    load = {}
    for f in flows:
        for u, v in zip(f.path[:-1], f.path[1:]):
            load[(u, v)] = load.get((u, v), 0.0) + f.bps
    links = []
    for l in topo.links:
        if l.type.value == "data":
            for u, v in ((l.u, l.v), (l.v, l.u)):
                links.append(LinkState(u, v, l.capacity_bps, load.get((u, v), 0.0), l.base_delay_ms))
    legit_bps = sum((1 - f.suspicion) * f.bps for f in flows)
    return ResponseContext(tick=0, risks={"DDoS": 0.8, "FlowTableSaturation": 0.1}, attack_class="DDoS",
                           victim="h5", suspects=["h1"], flows=flows,
                           switches={s: SwitchState(s, capacity, tcam_used) for s in topo.switches},
                           links=links, installed_rules=list(installed or []), base_latency_ms=2.0,
                           legit_demand_bps=legit_bps, topology=topo)


DROP_ATTACK = Rule("s1", {"src": "h1", "dst": "h5"}, "drop", 1000)
DROP_LEGIT = Rule("s2", {"src": "h3"}, "drop", 1000)


def test_empty_policy_keeps_full_risk_and_base_latency():
    ctx = _ctx()
    ev = PolicyEvaluator(ctx, [DROP_ATTACK], CFG)
    res = ev.evaluate(np.zeros((1, 1), dtype=bool))
    assert res.F[0, 0] == pytest.approx(0.9)                 # f1 = Σ_k R_k (nothing removed)
    assert res.F[0, 1] >= ctx.base_latency_ms                # f2 = L_base + ΔL
    assert res.F[0, 2] == pytest.approx(0.1)                 # f3 = O_s / C_s
    assert res.mitigation[0] == 0.0


def test_drop_rule_on_attack_aggregate_removes_threat():
    ctx = _ctx()
    ev = PolicyEvaluator(ctx, [DROP_ATTACK], CFG)
    res = ev.evaluate(np.array([[False], [True]]))
    w_attack, w_legit = 0.95 * 20000.0, 0.05 * 500.0          # threat weights s_f·pkt_rate_f
    assert res.mitigation[1] == pytest.approx(w_attack / (w_attack + w_legit))
    assert res.F[1, 0] == pytest.approx(0.9 * w_legit / (w_attack + w_legit))   # f1 = Σ_k R_k (1 − m)
    assert res.F[1, 1] < res.F[0, 1]                         # less attack load -> less queueing
    assert res.F[1, 2] == pytest.approx(0.101)               # one TCAM entry more at s1
    # collateral: the drop also removes the aggregate's legitimate part (1 − s)·bps (here 4 Mbit/s)
    assert -res.F[0, 3] - (-res.F[1, 3]) == pytest.approx(0.05 * 20000.0 * 500.0 * 8.0)


def test_drop_of_congesting_attack_restores_legit_throughput():
    ctx = _ctx(attack_pps=40000.0, attack_s=1.0)              # 160 Mbit/s on the 100 Mbit/s victim link
    ev = PolicyEvaluator(ctx, [DROP_ATTACK], CFG)
    res = ev.evaluate(np.array([[False], [True]]))
    legit = 0.95 * 500.0 * 800.0 * 8.0
    assert -res.F[0, 3] == pytest.approx(legit * 100e6 / (160e6 + 500.0 * 800.0 * 8.0))
    assert -res.F[1, 3] == pytest.approx(legit)
    assert not res.feasible[0] and res.feasible[1]           # T_legit below the minimum until the drop


def test_collateral_blocking_reduces_legit_throughput_and_feasibility():
    ctx = _ctx()
    ev = PolicyEvaluator(ctx, [DROP_LEGIT], CFG)
    res = ev.evaluate(np.array([[False], [True]]))
    assert -res.F[1, 3] < -res.F[0, 3]
    assert not res.feasible[1]                               # below min_legit_fraction of the demand
    assert res.feasible[0]


def test_meter_shares_rate():
    ctx = _ctx()
    w_attack, w_legit = 0.95 * 20000.0, 0.05 * 500.0
    meter = Rule("s1", {"src": "h1", "dst": "h5"}, "meter", 1000, rate_limit_pps=2000.0)
    ev = PolicyEvaluator(ctx, [meter], CFG)
    res = ev.evaluate(np.array([[True]]), replay=False)
    # min(L, λ)/λ of the attack aggregate passes
    assert res.mitigation[0] == pytest.approx(w_attack * (1.0 - 2000.0 / 20000.0) / (w_attack + w_legit))
    # a meter shared by two aggregates (20000 + 500 pps) passes the same share L/Σλ of each
    shared = Rule("s3", {"dst": "h5"}, "meter", 1000, rate_limit_pps=2050.0)
    ev = PolicyEvaluator(ctx, [shared], CFG)
    res = ev.evaluate(np.array([[True]]), replay=False)
    assert res.mitigation[0] == pytest.approx(0.9)


def test_tcam_constraint():
    ctx = _ctx(tcam_used=850, capacity=1000)                 # exactly at ρ·C
    ev = PolicyEvaluator(ctx, [DROP_ATTACK], CFG)
    res = ev.evaluate(np.array([[False], [True]]))
    assert res.feasible[0] and not res.feasible[1]           # one more entry violates (2.16)
    assert res.F[1, 2] == pytest.approx(0.851)
    # the greedy baseline only respects the physical capacity
    phys = ev.evaluate(np.array([[True]]), physical_only=True)
    assert phys.feasible[0]


def test_hard_and_soft_conflicts():
    same_prio = Rule("s1", {"src": "h1"}, "allow", 1000, origin="installed")
    ctx = _ctx(installed=[same_prio])
    ev = PolicyEvaluator(ctx, [DROP_ATTACK], CFG)
    res = ev.evaluate(np.array([[True]]))
    assert res.hard_conflicts[0] == 1 and not res.feasible[0]
    higher = Rule("s1", {"src": "h1"}, "allow", 2000, origin="installed")
    ctx = _ctx(installed=[higher])
    ev = PolicyEvaluator(ctx, [DROP_ATTACK], CFG)
    res = ev.evaluate(np.array([[True]]))
    assert res.hard_conflicts[0] == 0 and res.soft_conflicts[0] == 1
    assert res.mitigation[0] == 0.0                          # shadowed: the drop never acts
    assert hard_conflict(DROP_ATTACK, same_prio) and not hard_conflict(DROP_ATTACK, higher)
    assert soft_conflict(DROP_ATTACK, higher)


def test_conflicts_between_selected_candidates():
    a = Rule("s1", {"src": "h1"}, "drop", 1000)
    b = Rule("s1", {"dst": "h5"}, "meter", 1000, rate_limit_pps=10.0)
    ev = PolicyEvaluator(_ctx(), [a, b], CFG)
    res = ev.evaluate(np.array([[True, False], [True, True]]))
    assert res.hard_conflicts.tolist() == [0, 1]


def test_restore_policy_removes_unauthorised_rule_and_its_traffic():
    topo = Topology.fig3_1()
    ctx = make_context(topo, "PolicyViolation", np.random.default_rng(3))
    restore = [r for r in generate_candidates(ctx) if r.action == "restore_policy"]
    assert restore
    ev = PolicyEvaluator(ctx, restore[:1], CFG)
    res = ev.evaluate(np.array([[False], [True]]), replay=False)
    via = [f for f in ctx.flows if f.via_rule is not None]
    assert via and res.mitigation[1] > res.mitigation[0]
    assert res.F[1, 2] <= res.F[0, 2]                        # unauthorised entries leave the TCAM


def test_match_semantics():
    topo = Topology.fig3_1()
    spoofed = FlowAggregate("spoofed", "h5", "tcp", 80, 1.0, 60.0, topo.path("h1", "h5"), 0.9, spoofed=True)
    assert match_flow(Rule("s1", {"in_port": "h1"}, "drop", 1000), spoofed, "h1")
    assert not match_flow(Rule("s1", {"src": "h1"}, "drop", 1000), spoofed, "h1")
    est = FlowAggregate("h1", "h5", "tcp", 80, 1.0, 60.0, topo.path("h1", "h5"), 0.9)
    assert not match_flow(Rule("s1", {"in_port": "h1"}, "meter", 5, rate_limit_pps=1.0), est, "h1")
    assert match_flow(Rule("s1", {"dst": "h5", "dport": 80}, "drop", 1000), est, "h1")
    assert set(rule_to_json(DROP_ATTACK)) == {"switch", "match", "action", "priority", "rate_limit_pps",
                                              "idle_timeout", "hard_timeout", "cookie"}


@pytest.mark.parametrize("cls", ATTACK_CLASSES)
def test_candidates_and_vectorised_evaluation(cls):
    ctx = make_context(Topology.fig3_1(), cls, np.random.default_rng(11))
    cands = generate_candidates(ctx)
    assert 1 <= len(cands) <= 40
    assert len({r.cookie for r in cands}) == len(cands)
    ev = PolicyEvaluator(ctx, cands, CFG)
    X = np.random.default_rng(0).random((60, ev.m)) < 0.5
    batch = ev.evaluate(X, replay=False)
    single = [ev.evaluate(X[i:i + 1], replay=False).F[0] for i in range(5)]
    assert np.allclose(batch.F[:5], np.array(single))
    assert np.isfinite(batch.F).all() and batch.F.shape == (60, 4)


def test_replay_marks_borderline_policies():
    # TCAM just below ρ·C: a policy with one meter lands within 5 % of the bound -> replayed
    ctx = _ctx(tcam_used=830, capacity=1000)
    meter = Rule("s1", {"src": "h1", "dst": "h5"}, "meter", 1000, rate_limit_pps=2000.0)
    ev = PolicyEvaluator(ctx, [meter], CFG, seed=0)
    res = ev.evaluate(np.array([[True]]), replay=True)
    assert res.replayed[0]
    assert 0.8 < res.mitigation[0] < 1.0


def test_ground_truth_scoring():
    ctx = _ctx()
    gt = evaluate_ground_truth([DROP_ATTACK], ctx, CFG, synthesis_ms=12.0)
    assert gt["residual_risk_pct"] == pytest.approx(0.0)
    assert gt["synthesis_ms"] == 12.0
    none = evaluate_ground_truth([], ctx, CFG)
    assert none["residual_risk_pct"] == pytest.approx(100.0)
    assert none["tcam_pct"] == pytest.approx(10.0)
