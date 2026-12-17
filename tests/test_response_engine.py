"""End-to-end tests of the response: NSGA-II, baselines, benchmark, templates, engine, stability, adapters."""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import pytest

from dt_catgard.config import ResponseCfg
from dt_catgard.response import (DryRunAdapter, PolicyEvaluator, ResponseEngine, RollbackMonitor, RyuRestAdapter,
                                 StabilityController, differential_evolution, generate_candidates, greedy,
                                 make_context, run_benchmark, run_nsga2, save_logs, load_logs, select_template)
from dt_catgard.response.adapter import AdapterError
from dt_catgard.response.context import Rule
from dt_catgard.response.scenarios import ATTACK_CLASSES
from dt_catgard.topology import Topology

CFG = ResponseCfg()
TOPO = Topology.fig3_1()


@pytest.mark.parametrize("cls", ATTACK_CLASSES)
def test_nsga2_greedy_de_end_to_end(cls):
    ctx = make_context(TOPO, cls, np.random.default_rng(7))
    ev = PolicyEvaluator(ctx, generate_candidates(ctx), CFG, seed=0)
    res = run_nsga2(ev, CFG, seed=0)
    assert len(res.hv_history) == CFG.generations + 1
    assert res.n_evaluations == CFG.population * (CFG.generations + 1)
    # elitism keeps the front, but crowding truncation of a front larger than μ is not HV-monotone,
    # so only overall progress is checked
    assert res.hv_history[-1] >= res.hv_history[0] - 1e-12
    assert res.knee is not None and res.evaluation.feasible[res.knee]
    assert np.all(res.pareto_F == res.evaluation.F[res.knee], axis=1).any()      # knee is on the front
    g = greedy(ev, CFG)
    d = differential_evolution(ev, CFG, seed=0)
    assert g.bits.shape == d.bits.shape == (ev.m,)
    assert g.evaluation.F[0, 0] <= ev.evaluate(np.zeros((1, ev.m), bool)).F[0, 0] + 1e-12
    assert d.n_evaluations == CFG.population * (CFG.generations + 1)


def test_nsga2_is_reproducible_and_fast():
    ctx = make_context(TOPO, "DDoS", np.random.default_rng(1))
    cands = generate_candidates(ctx)
    a = run_nsga2(PolicyEvaluator(ctx, cands, CFG, seed=3), CFG, seed=3)
    b = run_nsga2(PolicyEvaluator(ctx, cands, CFG, seed=3), CFG, seed=3)
    assert np.array_equal(a.X, b.X) and a.hv_history == b.hv_history
    assert a.elapsed_ms < 5000.0                             # generous bound; measured time is reported


def test_benchmark_dataframe_and_logs(tmp_path):
    ctxs = [make_context(TOPO, c, np.random.default_rng(i)) for i, c in enumerate(ATTACK_CLASSES)]
    df, logs = run_benchmark(ctxs, CFG, seeds=[0])
    assert set(df["method"]) == {"greedy", "de", "nsga2_knee"} and len(df) == 12
    for col in ("residual_risk_pct", "added_latency_ms", "tcam_pct", "legit_gbps", "synthesis_ms", "feasible"):
        assert col in df.columns
    assert (df["synthesis_ms"] > 0).all()
    assert len(logs) == 4
    for log in logs:
        assert {"hv_history", "pareto", "knee", "attack_class", "context_id"} <= set(log)
        assert all(len(row) == 4 for row in log["pareto"])
    path = tmp_path / "logs.json"
    save_logs(logs, str(path))
    assert load_logs(str(path))[0]["context_id"] == logs[0]["context_id"]


@pytest.mark.parametrize("cls", ATTACK_CLASSES)
def test_templates_for_all_classes_within_time_limit(cls):
    ctx = make_context(TOPO, cls, np.random.default_rng(5))
    tr = select_template(ctx, CFG)
    assert tr.verified and tr.rules
    assert tr.select_ms < 10.0                               # ≪ 100 ms telemetry interval
    for r in tr.rules:
        assert r.origin == "template" and r.hard_timeout == CFG.template_timeout_s


def test_template_verification_detects_tcam_overflow():
    ctx = make_context(TOPO, "DDoS", np.random.default_rng(5))
    for s in ctx.switches.values():
        s.tcam_used = int(CFG.rho * s.tcam_capacity)
    tr = select_template(ctx, CFG)
    assert not tr.verified and "TCAM" in tr.reason


def test_engine_levels_versioning_and_dwell():
    adapter = DryRunAdapter()
    eng = ResponseEngine(CFG, adapter, seed=0)
    ctx = make_context(TOPO, "DDoS", np.random.default_rng(1))
    d0 = eng.respond(ctx, 0, now=0.0)
    assert not d0.applied and "log only" in d0.reason
    d2 = eng.respond(ctx, 2, now=10.0)
    assert d2.applied and d2.version == 1 and d2.feasible and d2.synthesis_ms > 0
    assert set(d2.objectives) == {"f1", "f2", "f3", "f4"} and d2.pareto and d2.hv_history
    d1 = eng.respond(ctx, 1, now=11.0)                       # within the 2 s dwell time
    assert not d1.applied and "dwell" in d1.reason
    d1 = eng.respond(ctx, 1, now=12.5)
    assert d1.applied and d1.version == 2
    ops = [(e.op, e.version) for e in adapter.log]
    assert ops == [("record", 1), ("install", 1), ("record", 2), ("install", 2)]   # version recorded first


def test_engine_no_feasible_policy_takes_no_action():
    ctx = make_context(TOPO, "DDoS", np.random.default_rng(1))
    ctx.legit_demand_bps *= 10.0                             # minimum throughput cannot be met
    eng = ResponseEngine(CFG, DryRunAdapter(), seed=0)
    d = eng.respond(ctx, 2, now=0.0)
    assert not d.applied and not d.feasible and "no automatic action" in d.reason


def test_engine_rollback_on_trigger():
    adapter = DryRunAdapter()
    eng = ResponseEngine(CFG, adapter, seed=0)
    ctx = make_context(TOPO, "DDoS", np.random.default_rng(1))
    d = eng.respond(ctx, 2, now=0.0)
    assert d.applied and adapter.current_version == 1
    ok = eng.check_rollback(ctx, observed_legit_bps=d.prediction["legit_bps"], observed_tcam_fill=[0.1],
                            now=5.0)
    assert not ok.rollback
    bad = eng.check_rollback(ctx, observed_legit_bps=0.1 * ctx.legit_demand_bps, observed_tcam_fill=[0.1],
                             now=6.0)
    assert bad.rollback and adapter.current_version == 0


def test_stability_hysteresis_dwell_rate_limit():
    cfg = ResponseCfg(dwell_s=2.0, hysteresis_sigma=2.0, max_changes_per_min=3)
    st = StabilityController(cfg, theta_on=0.5)
    rng = np.random.default_rng(0)
    for t in range(200):                                     # quiet period: σ_R estimated
        st.observe(0.2 + 0.02 * rng.standard_normal(), t * 0.1)
    assert 0.01 <= st.sigma < 0.05
    assert st.theta_on - st.theta_off >= 2 * st.sigma - 1e-12
    assert st.observe(0.55, 20.0)                            # on at θ_on
    assert st.observe(st.theta_on - 0.5 * (st.theta_on - st.theta_off), 20.1)   # stays on inside the band
    assert not st.observe(st.theta_off - 0.01, 20.2)         # off below θ_off
    assert st.can_change(0.0)[0]
    st.record_change(0.0)
    assert not st.can_change(1.0)[0] and st.can_change(2.0)[0]
    st.record_change(2.0)
    st.record_change(4.0)
    allowed, why = st.can_change(6.0)
    assert not allowed and "rate limit" in why
    assert st.can_change(60.5)[0]
    assert st.is_transient(4.5) and not st.is_transient(5.5)


def test_rollback_monitor_triggers():
    mon = RollbackMonitor(CFG)
    base = dict(legit_demand_bps=100.0, observed_legit_bps=95.0, observed_tcam_fill=[0.5])
    assert not mon.check(**base).rollback
    assert mon.check(**base, predicted_violation=0.1).rollback
    assert mon.check(**{**base, "observed_legit_bps": 50.0}).rollback
    assert mon.check(**{**base, "observed_tcam_fill": [0.9]}).rollback
    assert mon.check(**base, predicted_legit_bps=60.0).rollback
    assert mon.check(**base, predicted_link_bps=[100.0, 50.0], observed_link_bps=[100.0, 80.0]).rollback
    assert not mon.check(**base, predicted_link_bps=[100.0, 50.0], observed_link_bps=[101.0, 52.0]).rollback


def test_dry_run_adapter_versioning():
    ad = DryRunAdapter()
    rule = Rule("s1", {"src": "h1"}, "drop", 1000, cookie=7)
    ad.install([rule], 1)
    assert ad.current_version == 1 and ad.installed_rules()[0]["cookie"] == 7
    with pytest.raises(AdapterError):
        ad.install([rule], 1)
    ad.fail_install = True
    with pytest.raises(AdapterError):
        ad.install([rule], 2)
    assert ad.current_version == 1 and 2 in ad.versions       # recorded before the failed installation
    ad.rollback(0)
    assert ad.current_version == 0 and ad.installed_rules() == []
    with pytest.raises(AdapterError):
        ad.rollback(99)


def test_ryu_rest_adapter_contract():
    received = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            received.append((self.path, body))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"ok": true}')

        def do_GET(self):
            received.append((self.path, None))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"version": 4}')

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        ad = RyuRestAdapter(f"http://127.0.0.1:{server.server_port}")
        assert ad.current_version == 4
        ad.install([Rule("s2", {"in_port": "h3"}, "meter", 5, rate_limit_pps=100.0, cookie=9)], 5)
        ad.rollback(4)
    finally:
        server.shutdown()
    paths = [p for p, _ in received]
    assert paths == ["/dtcg/state", "/dtcg/policy", "/dtcg/rollback"]
    policy = received[1][1]
    assert policy["version"] == 5 and policy["rules"][0]["rate_limit_pps"] == 100.0
    assert set(policy["rules"][0]) == {"switch", "match", "action", "priority", "rate_limit_pps", "idle_timeout",
                                       "hard_timeout", "cookie"}
    assert received[2][1] == {"version": 4}


def test_dry_run_adapter_reuses_rolled_back_version():
    # as the stand's Ryu app: a number freed by a rollback may be installed again, not one in force
    ad = DryRunAdapter()
    rule = Rule("s1", {"src": "h1"}, "drop", 1000, cookie=7)
    ad.install([rule], 1)
    ad.rollback(0)
    ad.install([rule], 1)
    assert ad.current_version == 1 and ad.status[1] == "installed"
    with pytest.raises(AdapterError):
        ad.install([rule], 1)
    ad.install([rule], 2)
    with pytest.raises(AdapterError):
        ad.install([rule], 2)
