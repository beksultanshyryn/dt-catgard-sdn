"""The selection guard of level 2 (nsga2.admissibility, engine.level2_selection): the knee (2.17) over the
admissible policies of the front, the fallback to the level-1 template, the alert; the per-port table-miss
candidates of a control-plane flood (candidates.py)."""
from __future__ import annotations

import numpy as np
import pytest

from dt_catgard.config import ResponseCfg
from dt_catgard.response import (DryRunAdapter, PolicyEvaluator, ResponseEngine, generate_candidates, knee_point,
                                 make_context, run_nsga2)
from dt_catgard.response import engine as engine_mod
from dt_catgard.response.context import Rule
from dt_catgard.response.engine import NOTE_TEMPLATE_FALLBACK, level2_selection
from dt_catgard.response.moea import run_moead, run_nsga3, run_random
from dt_catgard.response.nsga2 import NOTE_KNEE, NOTE_NO_ADMISSIBLE, admissibility
from dt_catgard.response.rules import PRIO_MISS_METER, PRIO_TABLE_MISS, TEMPLATE_MISS_METER_PPS
from dt_catgard.topology import Topology

CFG = ResponseCfg(population=30, generations=8)
TOPO = Topology.fig3_1()


def test_knee_point_over_the_admissible_subset():
    F = np.array([[0.0, 1.0], [0.1, 0.1], [1.0, 0.0], [0.5, 0.5]])
    feasible = np.ones(4, dtype=bool)
    assert knee_point(F, feasible, np.zeros(4), 0.1) == 1
    # without the point (0.1, 0.1) the remaining three are mutually non-dominated; the middle one is nearest
    assert knee_point(F, feasible, np.zeros(4), 0.1, admissible=np.array([True, False, True, True])) == 3
    assert knee_point(F, feasible, np.zeros(4), 0.1, admissible=np.zeros(4, dtype=bool)) is None


def test_run_nsga2_reports_admissibility():
    ctx = make_context(TOPO, "DDoS", np.random.default_rng(1))
    ev = PolicyEvaluator(ctx, generate_candidates(ctx), CFG, seed=0)
    res = run_nsga2(ev, CFG, seed=0)
    assert res.note == NOTE_KNEE and res.knee is not None and res.r0 > 0 and res.n_admissible >= 1
    assert res.evaluation.F[res.knee, 0] < res.r0 - res.delta_r
    adm, r0, delta = admissibility(ev, res.evaluation.F, ev.resolution())
    assert r0 == pytest.approx(res.r0) and delta == pytest.approx(res.delta_r) and adm[res.knee]
    assert res.n_evaluations == CFG.population * (CFG.generations + 1)   # the empty policy is a reference
    for fn in (run_nsga3, run_moead, run_random):                          # the same rule for the other MOEAs
        r = fn(PolicyEvaluator(ctx, generate_candidates(ctx), CFG, seed=0), CFG, seed=0)
        assert r.note == NOTE_KNEE and r.r0 == pytest.approx(res.r0)


def _idle_candidates(ctx):
    """Candidates that act on no aggregate: every policy keeps the risk of the empty policy (a flat front)."""
    sw = TOPO.attached_switch(ctx.suspects[0])
    return [Rule(sw, {"src": "nobody"}, "drop", 1000 + i) for i in range(3)]


def test_flat_front_falls_back_to_the_template(monkeypatch):
    ctx = make_context(TOPO, "DDoS", np.random.default_rng(1))
    monkeypatch.setattr(engine_mod, "generate_candidates", lambda c, **kw: _idle_candidates(c))
    eng = ResponseEngine(CFG, DryRunAdapter(), seed=0)
    d = eng.respond(ctx, 2, now=0.0)
    assert d.note == NOTE_TEMPLATE_FALLBACK and d.applied and d.rules
    assert all(r.origin == "template" for r in d.rules) and "template" in d.reason
    assert d.objectives["f1"] < sum(ctx.risks.values())
    # the same selection without the engine (the live responder)
    cands = _idle_candidates(ctx)
    ev = PolicyEvaluator(ctx, cands, CFG, seed=0)
    res = run_nsga2(ev, CFG, seed=0)
    assert res.note == NOTE_NO_ADMISSIBLE and res.knee is None and res.n_admissible == 0
    rules, note, _, check, ok = level2_selection(ctx, CFG, ev, res, cands, reverify=False)
    assert note == NOTE_TEMPLATE_FALLBACK and ok and [r.match for r in rules] == [r.match for r in d.rules]


def test_no_resolvable_effect_alerts_the_operator(monkeypatch):
    ctx = make_context(TOPO, "DDoS", np.random.default_rng(1))
    for f in ctx.flows:
        f.suspicion = 0.0            # no threat weight: no policy, not even the template, changes the risk
    monkeypatch.setattr(engine_mod, "generate_candidates", lambda c, **kw: _idle_candidates(c))
    eng = ResponseEngine(CFG, DryRunAdapter(), seed=0)
    d = eng.respond(ctx, 2, now=0.0)
    assert d.note == NOTE_NO_ADMISSIBLE and not d.applied and not d.rules and not d.feasible
    assert "alert the operator" in d.reason


def test_knee_is_still_taken_when_admissible():
    ctx = make_context(TOPO, "DDoS", np.random.default_rng(1))
    eng = ResponseEngine(CFG, DryRunAdapter(), seed=0)
    d = eng.respond(ctx, 2, now=0.0)
    assert d.note == NOTE_KNEE and d.applied and d.rules
    assert eng.respond(ctx, 1, now=10.0).note == "template" and eng.respond(ctx, 0, now=20.0).note == "log"


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_control_plane_flood_candidates_cover_every_suspect_port(seed):
    ctx = make_context(TOPO, "ControlPlaneFlood", np.random.default_rng(seed))
    cands = generate_candidates(ctx)
    for s in ctx.suspects:
        sw = TOPO.attached_switch(s)
        port = [c for c in cands if c.switch == sw and c.match == {"in_port": s} and c.priority <= PRIO_MISS_METER]
        assert any(c.action == "drop" and c.priority == PRIO_MISS_METER for c in port)
        meters = {c.rate_limit_pps: c.priority for c in port if c.action == "meter"}
        assert {TEMPLATE_MISS_METER_PPS, 0.3 * TEMPLATE_MISS_METER_PPS} <= set(meters)
        assert max(meters) <= TEMPLATE_MISS_METER_PPS and min(meters.values()) > PRIO_TABLE_MISS
        assert len(set(meters.values())) == len(meters)          # distinct priorities: no hard conflict
    assert all(c.rate_limit_pps <= TEMPLATE_MISS_METER_PPS for c in cands
               if c.action == "meter" and c.priority < PRIO_MISS_METER)
    # the twin: the port's drop acts on its table-miss aggregate
    ev = PolicyEvaluator(ctx, cands, CFG, seed=0)
    j = next(i for i, c in enumerate(cands) if c.action == "drop" and c.priority == PRIO_MISS_METER)
    x = np.zeros(len(cands), dtype=bool)
    x[j] = True
    assert ev.active_mask(x)[j]
    assert ev.evaluate(x[None, :], replay=False).F[0, 0] < ev.evaluate(np.zeros((1, len(cands)), bool)).F[0, 0]


def test_control_plane_flood_candidates_without_a_table_miss_aggregate():
    """The twin sees no table-miss aggregate on the suspect's port (its residual hidden by the counters): the
    per-port rules are proposed all the same, at the budget rates."""
    ctx = make_context(TOPO, "ControlPlaneFlood", np.random.default_rng(2))
    ctx.flows = [f for f in ctx.flows if f.dst is not None]
    cands = generate_candidates(ctx)
    s = ctx.suspects[0]
    port = [c for c in cands if c.match == {"in_port": s} and c.priority <= PRIO_MISS_METER]
    assert {c.action for c in port} == {"drop", "meter"}
    assert sorted(c.rate_limit_pps for c in port if c.action == "meter") == [0.3 * TEMPLATE_MISS_METER_PPS,
                                                                            TEMPLATE_MISS_METER_PPS]


def test_restore_policy_is_admissible_while_unauthorised_rules_are_installed():
    """A flat f1 (the unauthorised rule carries no traffic at the decision) must not drop restore_policy:
    removing the unauthorised rules is the predicted effect the twin resolves (nsga2.restore_effect)."""
    from dt_catgard.response.nsga2 import restore_effect
    from dt_catgard.response.rules import RESTORE_POLICY
    ctx = make_context(TOPO, "PolicyViolation", np.random.default_rng(2))
    assert any(not r.authorised for r in ctx.installed_rules)
    cands = generate_candidates(ctx)
    ev = PolicyEvaluator(ctx, cands, CFG, seed=0)
    j = [i for i, r in enumerate(cands) if r.action == RESTORE_POLICY]
    assert j, "a policy-violation context has a restore_policy candidate"
    X = np.zeros((2, ev.m), dtype=bool)
    X[1, j[0]] = True
    e = ev.evaluate(X, replay=False)
    flat = np.vstack([e.F[0], e.F[0]])                       # as if the twin predicted no change of f1
    adm, r0, delta = admissibility(ev, flat, ev.resolution(), X)
    assert not adm[0] and adm[1]
    assert list(restore_effect(ev, X)) == [False, True]
    assert not admissibility(ev, flat, ev.resolution())[0].any()        # without X: the f1 rule alone
    for r in ctx.installed_rules:
        r.authorised = True                                   # nothing to restore: the rule does not apply
    assert not restore_effect(ev, X).any()


def test_recovery_first_rule_prefers_recovering_policies_with_the_most_legitimate_traffic():
    from dt_catgard.response.nsga2 import select_recovery_first
    ctx = make_context(TOPO, "DDoS", np.random.default_rng(3))
    cands = generate_candidates(ctx)
    ev = PolicyEvaluator(ctx, cands, CFG, seed=0)
    res = run_nsga2(ev, CFG, seed=0)
    e = res.evaluation
    assert e.attack_left is not None and e.attack_left.shape == (len(e),) and np.all((e.attack_left >= -1e-9) & (e.attack_left <= 1 + 1e-9))
    assert float(e.attack_left[0]) <= 1.0
    j = select_recovery_first(e, e.feasible, None, 0.10, 0.0, res.X, ev.is_meter)
    assert j is not None and e.feasible[j]
    rec = np.flatnonzero(e.feasible & (e.attack_left <= 0.10))
    if rec.size:
        assert e.attack_left[j] <= 0.10
        assert e.legit_bps[j] >= e.legit_bps[rec].max() - 1e-6 or (res.X[j] & ev.is_meter).any() is False
    else:
        assert e.attack_left[j] <= e.attack_left[e.feasible].min() + 1e-9
    # the empty policy leaves everything
    empty = ev.evaluate(np.zeros((1, ev.m), dtype=bool), replay=False)
    assert abs(float(empty.attack_left[0]) - 1.0) < 1e-9
    # the switch of the configuration
    cfg2 = ResponseCfg(**{**CFG.__dict__, "selection": "recovery_first", "recovery_margin": 0.05})
    res2 = run_nsga2(PolicyEvaluator(ctx, cands, cfg2, seed=0), cfg2, seed=0)
    assert res2.note == NOTE_KNEE and res2.knee is not None
