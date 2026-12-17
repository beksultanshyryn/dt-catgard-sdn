"""Risk assessment (section 2.4, formulas (2.12)-(2.13), algorithm 1 lines 7-10).

Rule "lower_bound" (risk.rule, the author's decision of 17.10.2026): the size of the risk, the confidence
in it and the trust in the twin's state are kept apart.

    R_k(t)  = p_k^cal · I_k · C_asset                                  (2.12)
    R(t)    = max_k R_k(t),  k* = argmax_k R_k(t)                      (2.13)
    R⁻(t)   = max(0, p_k*^cal − u_t) · I_k* · C_asset                  lower bound over the ensemble

p_k^cal -- calibrated probability of attack class k (temperature (2.9), mean over the ensemble);
I_k     -- severity of class k; C_asset -- criticality of the victim asset
           (set by the administrator by node role; not learned);
u_t     -- spread of the ensemble (ensemble_uncertainty).

An automatic action takes its level from R⁻: R⁻ >= θ_high -> level 1 (pre-verified template),
θ_R <= R⁻ < θ_high -> level 2 (NSGA-II in the twin). R⁻ < θ_R <= R -> the members disagree: an alert
for the operator, no automatic action. R < θ_R -> log only. Freshness_t (2.3) is not a factor of the
risk: below the operational limit (twin.freshness_min) an automatic action is not admitted and only an
alert is raised. Uncertainty can therefore only lower the level of an automatic action and stale
telemetry cannot lower the risk of the attack that delays it; both hand the decision to the operator.

Rule "product" (the earlier edition): R_k = p_k · I_k · C_asset · (1 + u_t) · Freshness_t, levels by R
(uncertainty raised the risk as a conservative upper estimate, staleness lowered it), the same freshness
limit; then R⁻ = R.

ASSUMPTION (the text does not define the risk of an unknown anomaly): a window
flagged by the forecast branch while the class head says "normal" produces an
alert for investigation, not an automatic action (section 3.2: the output of
the forecast branch is a warning passed on to classification or investigation).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from ..config import RiskCfg, TwinCfg
from ..schema import CLASSES, NORMAL
from ..topology import Topology


@dataclass
class RiskAssessment:
    tick: int
    probs: np.ndarray
    u: float
    freshness: float
    victim: Optional[str]
    asset: float
    risks: Dict[str, float]
    R: float
    R_low: float                  # lower bound over the ensemble: the risk an automatic action follows
    top_class: str
    anomaly: bool
    level: int                    # 0 = log only, 1 = template, 2 = NSGA-II
    blocked: bool                 # autonomous action blocked by freshness
    action: str                   # "log" | "alert" | "template" | "nsga2"
    reasons: List[str] = field(default_factory=list)


class RiskModel:
    def __init__(self, cfg: RiskCfg, twin_cfg: TwinCfg, topology: Topology):
        self.cfg = cfg
        self.twin_cfg = twin_cfg
        self.topology = topology

    def asset_value(self, node: Optional[str]) -> float:
        if node is None:
            return max(self.cfg.asset_by_role.values())   # unknown victim: conservative
        if node in self.cfg.asset_overrides:
            return float(self.cfg.asset_overrides[node])
        return float(self.cfg.asset_by_role[self.topology.role_of(node).value])

    def assess(self, probs: np.ndarray, u: float, freshness: float, victim: Optional[str], anomaly: bool,
               tick: int = 0) -> RiskAssessment:
        c = self.cfg
        asset = self.asset_value(victim)
        if c.rule == "lower_bound":
            factor = asset
        elif c.rule == "product":
            factor = asset * (1.0 + u) * freshness
        else:
            raise ValueError(f"unknown risk.rule {c.rule!r} (lower_bound | product)")
        risks = {k: float(probs[i] * c.impact[k] * factor) for i, k in enumerate(CLASSES) if i != NORMAL}
        top = max(risks, key=risks.get)
        r = risks[top]
        r_low = r if c.rule == "product" else \
            float(max(0.0, probs[CLASSES.index(top)] - u) * c.impact[top] * asset)
        reasons: List[str] = []
        if r_low >= c.theta_high:
            level, action = 1, "template"
        elif r_low >= c.theta_r:
            level, action = 2, "nsga2"
        else:
            level, action = 0, "log"
        if level == 0 and r >= c.theta_r:
            action = "alert"
            reasons.append(f"ensemble spread u = {u:.2f}: risk {r:.2f} >= θ_R, lower bound {r_low:.2f} < θ_R; "
                           "the operator decides")
        if level == 0 and anomaly and int(np.argmax(probs)) == NORMAL:
            action = "alert"
            reasons.append("forecast-branch anomaly without a known class")
        blocked = False
        if level > 0 and freshness < self.twin_cfg.freshness_min:
            blocked = True
            action = "alert"
            reasons.append(f"freshness {freshness:.2f} < {self.twin_cfg.freshness_min}: automation blocked")
        return RiskAssessment(tick=tick, probs=probs, u=u, freshness=freshness, victim=victim, asset=asset,
                              risks=risks, R=r, R_low=r_low, top_class=top, anomaly=anomaly, level=level,
                              blocked=blocked, action=action, reasons=reasons)


def ensemble_uncertainty(member_probs: Sequence[np.ndarray]) -> float:
    """u_t: spread of the calibrated probabilities over ensemble members.
    ASSUMPTION: the largest per-class standard deviation (conservative)."""
    p = np.stack(member_probs)
    if p.shape[0] < 2:
        return 0.0
    return float(p.std(axis=0, ddof=1).max())


def locate_victim(node_residual: np.ndarray, node_names: Sequence[str], normal_scale: Optional[np.ndarray] = None,
                  candidates: Optional[Sequence[int]] = None) -> Optional[str]:
    """Asset under attack: the node whose forecast residual deviates most from its normal level
    (``candidates``: only these node indices, e.g. the hosts for the target of a DDoS attack).
    ASSUMPTION: the text does not say how the victim asset is identified."""
    r = np.asarray(node_residual, dtype=np.float64)
    if normal_scale is not None:
        r = r / np.maximum(normal_scale, 1e-9)
    if candidates is not None:
        keep = np.full(r.shape, np.nan)
        idx = np.asarray(list(candidates), dtype=np.int64)
        keep[idx] = r[idx]
        r = keep
    if not np.isfinite(r).any():
        return None
    return node_names[int(np.nanargmax(r))]
