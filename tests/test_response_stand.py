"""experiments/response_stand.py: quality indicators and the summary over contexts."""
import numpy as np

from dt_catgard.experiments.response_stand import add_indicators, igd_plus, summarize


def test_igd_plus():
    R = np.array([[0.0, 1.0], [1.0, 0.0]])
    assert igd_plus(R, R) == 0.0
    A = np.array([[0.5, 1.0]])
    # to (0, 1): dominated by 0.5 in the first objective -> 0.5; to (1, 0): 1.0 in the second
    assert abs(igd_plus(A, R) - 0.75) < 1e-12


def _rows():
    rows = []
    rng = np.random.default_rng(0)
    for c in range(6):
        base = rng.random((5, 4))
        for m, shift in (("nsga2", 0.0), ("nsga3", 0.02), ("moead", 0.1), ("random", 0.3)):
            for s in range(3):
                front = (base + shift + 0.01 * s).tolist()
                rows.append(dict(run="r%d" % c, episode=1, cls="DDoS", kind="syn", method=m, seed=s, feasible=True,
                                 true_residual_risk_pct=10 + 100 * shift, true_legit_mbps=20 - 10 * shift,
                                 pred_tcam_pct=1.0, pred_added_latency_ms=0.1, n_rules=3, synthesis_ms=100.0,
                                 legit_demand_mbps=20.0, true_legit_none_mbps=21.0, front=front))
        rows.append(dict(run="r%d" % c, episode=1, cls="DDoS", kind="syn", method="greedy", seed=0, feasible=True,
                         true_residual_risk_pct=0.0, true_legit_mbps=5.0, pred_tcam_pct=2.0, pred_added_latency_ms=0.0,
                         n_rules=8, synthesis_ms=10.0, legit_demand_mbps=20.0, true_legit_none_mbps=21.0, front=[]))
    return rows


def test_indicators_and_summary_rank_the_methods():
    rows = _rows()
    add_indicators(rows)
    hv = {m: np.mean([r["hv"] for r in rows if r["method"] == m]) for m in ("nsga2", "moead", "random")}
    assert hv["nsga2"] > hv["moead"] > hv["random"]
    assert all(r["hv"] is None for r in rows if r["method"] == "greedy")
    s = summarize(rows)
    t = s["tests"]["hv"]
    assert t["contexts"] == 6 and t["friedman_p"] < 0.05
    other = {p["other"]: p for p in t["nsga2_vs"]}
    assert other["random"]["median_diff"] > 0 and other["random"]["p_holm"] >= other["random"]["p"]
    assert s["methods"]["greedy"]["legit_share_pct"]["median"] < s["methods"]["nsga2"]["legit_share_pct"]["median"]


def test_run_methods_adds_the_least_risk_point_of_the_nsga2_front():
    from dt_catgard.config import ResponseCfg
    from dt_catgard.experiments.response_stand import run_methods
    from test_stand_context import _state
    st = _state(bypass=True)
    ep = dict(event="attack_start", id=1, attacker=["h4"], victim="h6", **{"class": "PolicyViolation"},
              params=dict(kind="acl_bypass", subtype="acl_bypass", server="h6", port=22, switch="s3"))
    ctx, _ = st.context({"PolicyViolation": 0.55, "DDoS": 0.02, "FlowTableSaturation": 0.02,
                         "ControlPlaneFlood": 0.02}, "PolicyViolation", "h6", episode=ep)
    rows = run_methods(ctx, dict(run="r1", episode=1, cls="PolicyViolation", kind="acl_bypass"),
                       ResponseCfg(population=20, generations=5), seeds=[0], methods=("nsga2", "greedy"))
    by = {r["method"]: r for r in rows}
    assert set(by) == {"nsga2", "nsga2_minrisk", "greedy"}
    assert by["nsga2_minrisk"]["pred_residual_risk_pct"] <= by["nsga2"]["pred_residual_risk_pct"] + 1e-9
    assert by["nsga2_minrisk"]["front"] == [] and by["nsga2"]["front"]
    assert len(by["nsga2"]["hv_history"]) == 6 and len(by["nsga2"]["knee_f"]) == 4    # 5 generations + initial
    assert "hv_history" not in by["nsga2_minrisk"]
    add_indicators(rows)
    assert by["nsga2_minrisk"]["hv"] is None and by["nsga2"]["hv"] is not None
    s = summarize(rows)
    assert list(s["methods"]) == ["greedy", "nsga2", "nsga2_minrisk"]


def test_capacity_override_makes_full_tables_infeasible():
    """Offline sweep of the capacity axis (v2x): the recorded occupancy stays, the capacity changes."""
    import numpy as np
    from dt_catgard.config import ResponseCfg
    from dt_catgard.experiments.response_stand import with_tcam_capacity
    from dt_catgard.response import PolicyEvaluator, generate_candidates, make_context
    from dt_catgard.topology import Topology
    ctx = make_context(Topology.fig3_1(), "DDoS", np.random.default_rng(1))
    used = max(s.tcam_used for s in ctx.switches.values())
    cands = generate_candidates(ctx)
    cfg = ResponseCfg(population=10, generations=2)
    X = np.ones((1, len(cands)), dtype=bool)
    before = PolicyEvaluator(ctx, cands, cfg, seed=0).evaluate(X, replay=False)
    with_tcam_capacity(ctx, max(1, int(used / cfg.rho) - 1))
    assert all(s.tcam_capacity == max(1, int(used / cfg.rho) - 1) for s in ctx.switches.values())
    after = PolicyEvaluator(ctx, cands, cfg, seed=0).evaluate(X, replay=False)
    assert after.tcam_fill.max() > before.tcam_fill.max() and not after.feasible[0]
