import numpy as np
import pytest

from dt_catgard.config import RiskCfg, TwinCfg
from dt_catgard.risk import RiskModel, ensemble_uncertainty, locate_victim
from dt_catgard.topology import Topology

TOPO = Topology.fig3_1()


def model(rule: str = "lower_bound"):
    return RiskModel(RiskCfg(rule=rule), TwinCfg(), TOPO)


def test_default_rule_is_lower_bound():
    assert RiskCfg().rule == "lower_bound"


def test_lower_bound_example():
    """The example of the note on risk with the rule of 17.10.2026: p(DDoS) = 0.70 after calibration,
    I = 0.8, C = 1.0, u = 0.06, Freshness = 0.82 -> R = 0.56 (no freshness or uncertainty factor),
    R⁻ = (0.70 − 0.06)·0.8 = 0.512 -> level 2 with θ_R = 0.4, θ_high = 0.7."""
    p = np.array([0.02, 0.70, 0.05, 0.18, 0.05])
    a = model().assess(p, u=0.06, freshness=0.82, victim="h6", anomaly=False)
    assert abs(a.risks["DDoS"] - 0.70 * 0.8 * 1.0) < 1e-12 and abs(a.R - 0.56) < 1e-12
    assert abs(a.R_low - 0.64 * 0.8) < 1e-12 and a.top_class == "DDoS"
    assert a.level == 2 and a.action == "nsga2" and not a.blocked


def test_product_rule_example():
    """The same example with the earlier rule: R(DDoS) = 0.70·0.8·1.0·1.06·0.82 = 0.49, level 2."""
    p = np.array([0.02, 0.70, 0.05, 0.18, 0.05])
    a = model("product").assess(p, u=0.06, freshness=0.82, victim="h6", anomaly=False)
    assert abs(a.risks["DDoS"] - 0.70 * 0.8 * 1.0 * 1.06 * 0.82) < 1e-9
    assert round(a.R, 2) == 0.49 and a.R_low == a.R and a.top_class == "DDoS"
    assert a.level == 2 and a.action == "nsga2" and not a.blocked


@pytest.mark.parametrize("rule", ["lower_bound", "product"])
def test_levels_and_freshness_block(rule):
    m = model(rule)
    p = np.array([0.0, 0.95, 0.0, 0.05, 0.0])
    assert m.assess(p, 0.0, 1.0, "h6", False).level == 1
    stale = m.assess(p, 0.0, 0.55, "h6", False)
    assert stale.blocked and stale.action == "alert"
    low = m.assess(np.array([0.9, 0.05, 0.02, 0.02, 0.01]), 0.0, 1.0, "h1", False)
    assert low.level == 0 and low.action == "log"


def test_unknown_anomaly_alert():
    a = model().assess(np.array([0.97, 0.01, 0.01, 0.005, 0.005]), 0.0, 1.0, "h3", anomaly=True)
    assert a.level == 0 and a.action == "alert"


def test_uncertainty_lowers_the_level_and_alerts_the_operator():
    """lower_bound: u does not change R; the lower bound R⁻ falls with u, so an automatic action loses its
    level, and R⁻ < θ_R <= R hands the decision to the operator (an alert, no automatic action)."""
    m = model()
    p = np.array([0.02, 0.92, 0.02, 0.02, 0.02])
    sure, unsure = m.assess(p, 0.0, 1.0, "h6", False), m.assess(p, 0.2, 1.0, "h6", False)
    assert sure.R == unsure.R and unsure.R_low < sure.R_low
    assert sure.level == 1 and unsure.level == 2                 # 0.736 -> (0.92 - 0.2)·0.8 = 0.576
    split = m.assess(p, 0.5, 1.0, "h6", False)                   # (0.92 - 0.5)·0.8 = 0.336 < 0.4 <= 0.736
    assert split.level == 0 and split.action == "alert" and not split.blocked
    assert any("operator" in r for r in split.reasons)
    # the earlier rule raised the risk with u: an uncertain ensemble got an automatic action, a sure one not
    old = model("product")
    host = np.array([0.0, 0.99, 0.0, 0.01, 0.0])                   # DDoS on h1 (C = 0.5): 0.99·0.8·0.5 = 0.396
    assert old.assess(host, 0.0, 1.0, "h1", False).level == 0
    assert old.assess(np.array([0.0, 0.9, 0.05, 0.05, 0.0]), 0.2, 1.0, "h1", False).level == 2   # 0.432
    assert m.assess(np.array([0.0, 0.9, 0.05, 0.05, 0.0]), 0.2, 1.0, "h1", False).level == 0


def test_freshness_is_not_a_factor_of_the_risk():
    """lower_bound: a stale state does not lower the risk (an attack that delays the telemetry cannot hide
    its risk this way); below the limit it only stops the automatic action."""
    m = model()
    p = np.array([0.0, 0.0, 0.0, 0.9, 0.1])                      # control-plane flood at the controller
    fresh, late, stale = (m.assess(p, 0.0, f, "c0", False) for f in (1.0, 0.7, 0.5))
    assert fresh.R == late.R == stale.R and fresh.level == late.level == 1 and not late.blocked
    assert stale.blocked and stale.action == "alert"
    old = model("product")
    assert old.assess(p, 0.0, 0.7, "c0", False).R < old.assess(p, 0.0, 1.0, "c0", False).R


def test_asset_values_and_ensemble_spread():
    m = model()
    assert m.asset_value("c0") == 1.0 and m.asset_value("s2") == 0.8 and m.asset_value("h1") == 0.5
    assert m.asset_value("h6") == 1.0
    p = np.array([0.1, 0.6, 0.1, 0.1, 0.1])
    assert ensemble_uncertainty([p, p]) == 0.0
    assert ensemble_uncertainty([p, np.array([0.1, 0.4, 0.3, 0.1, 0.1])]) > 0


def test_unknown_rule():
    with pytest.raises(ValueError):
        model("sum").assess(np.array([0.2, 0.2, 0.2, 0.2, 0.2]), 0.0, 1.0, "h1", False)


def test_locate_victim():
    r = np.zeros(10)
    r[TOPO.index["h6"]] = 5.0
    assert locate_victim(r, TOPO.node_names) == "h6"
