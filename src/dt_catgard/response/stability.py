"""Loop stability (2.18) and rollback monitoring (section 2.5).

StabilityController implements the three mechanisms of (2.18):
  * hysteresis: the response switches on at θ_on = θ_R and off only below
    θ_off = θ_on − hysteresis_sigma·σ_R, where σ_R is the online standard
    deviation of R(t) estimated (EWMA) over ticks without an active response;
  * dwell: a policy is held at least dwell_s seconds before it may change;
  * rate limit: at most max_changes_per_min policy changes per minute;
and flags telemetry of the transient period after every change, which must not
be used for online adaptation.

RollbackMonitor checks the four rollback triggers after a policy is applied.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Deque, List, Optional, Sequence, Tuple

import numpy as np

from ..config import ResponseCfg

# ASSUMPTION: values the dissertation does not give
SIGMA_EWMA_ALPHA = 0.05          # weight of a new tick in the EWMA of R and R²
SIGMA_MIN = 0.01                 # floor of σ_R before enough quiet ticks were seen
TRANSIENT_S = 1.0                # telemetry after a policy change is flagged for this long
DIVERGENCE_REL = 0.25            # rollback if observation and twin prediction differ by > 25 % (relative)


class StabilityController:
    """Hysteresis, dwell time and rate limit of policy changes (2.18)."""

    def __init__(self, cfg: ResponseCfg, theta_on: float, transient_s: float = TRANSIENT_S):
        self.cfg = cfg
        self.theta_on = float(theta_on)
        self.transient_s = transient_s
        self._mean: Optional[float] = None
        self._sq: Optional[float] = None
        self.active = False
        self.last_change: Optional[float] = None
        self.changes: Deque[float] = deque()

    # ------------------------------------------------------------- σ_R, θ_off
    def observe(self, risk: float, now: float) -> bool:
        """Feed R(t); returns True while a response should be active (hysteresis).

        σ_R is updated only on ticks without an active response (the response
        itself changes R).
        """
        if not self.active:
            a = SIGMA_EWMA_ALPHA
            if self._mean is None:
                self._mean, self._sq = risk, risk * risk
            else:
                self._mean = (1 - a) * self._mean + a * risk
                self._sq = (1 - a) * self._sq + a * risk * risk
        if not self.active and risk >= self.theta_on:
            self.active = True
        elif self.active and risk < self.theta_off:
            self.active = False
        return self.active

    @property
    def sigma(self) -> float:
        if self._mean is None:
            return SIGMA_MIN
        return max(SIGMA_MIN, math.sqrt(max(0.0, self._sq - self._mean ** 2)))

    @property
    def theta_off(self) -> float:
        """θ_off = θ_on − hysteresis_sigma·σ_R, so θ_on − θ_off ≥ 2σ_R (2.18)."""
        return self.theta_on - self.cfg.hysteresis_sigma * self.sigma

    # ------------------------------------------------------ dwell, rate limit
    def can_change(self, now: float) -> Tuple[bool, str]:
        """(allowed, reason) for a policy change at time ``now`` (seconds)."""
        if self.last_change is not None and now - self.last_change < self.cfg.dwell_s:
            return False, f"dwell: policy held {now - self.last_change:.2f} s < {self.cfg.dwell_s} s"
        while self.changes and now - self.changes[0] >= 60.0:
            self.changes.popleft()
        if len(self.changes) >= self.cfg.max_changes_per_min:
            return False, f"rate limit: {len(self.changes)} changes in the last minute"
        return True, "ok"

    def record_change(self, now: float) -> None:
        self.last_change = now
        self.changes.append(now)

    def is_transient(self, now: float) -> bool:
        """True if telemetry at ``now`` belongs to the transient period after a change."""
        return self.last_change is not None and 0.0 <= now - self.last_change < self.transient_s


@dataclass
class RollbackCheck:
    rollback: bool
    reasons: List[str]


class RollbackMonitor:
    """Rollback triggers after a policy is applied (section 2.5).

    Roll back to the recorded safe version if
      1. the twin predicts a constraint violation,
      2. legitimate throughput drops below min_legit_fraction·demand,
      3. the TCAM fill of some switch exceeds the margin ρ,
      4. observed behaviour diverges substantially from the twin's prediction
         (ASSUMPTION: relative difference > DIVERGENCE_REL on legitimate throughput
         or on any link load).
    """

    def __init__(self, cfg: ResponseCfg, divergence_rel: float = DIVERGENCE_REL):
        self.cfg = cfg
        self.divergence_rel = divergence_rel

    def check(self, *, legit_demand_bps: float, observed_legit_bps: float, observed_tcam_fill: Sequence[float],
              predicted_violation: float = 0.0, predicted_legit_bps: Optional[float] = None,
              predicted_link_bps: Optional[Sequence[float]] = None,
              observed_link_bps: Optional[Sequence[float]] = None) -> RollbackCheck:
        reasons = []
        if predicted_violation > 0:
            reasons.append(f"twin predicts a constraint violation ({predicted_violation:.3g})")
        t_min = self.cfg.min_legit_fraction * legit_demand_bps
        if observed_legit_bps < t_min:
            reasons.append(f"legitimate throughput {observed_legit_bps:.3g} < minimum {t_min:.3g} bit/s")
        fill = np.asarray(observed_tcam_fill, dtype=float)
        if fill.size and fill.max() > self.cfg.rho:
            reasons.append(f"TCAM fill {fill.max():.3f} > rho = {self.cfg.rho}")
        if predicted_legit_bps is not None and _rel(observed_legit_bps, predicted_legit_bps) > self.divergence_rel:
            reasons.append("observed legitimate throughput diverges from the twin prediction")
        if predicted_link_bps is not None and observed_link_bps is not None:
            pred = np.asarray(predicted_link_bps, dtype=float)
            obs = np.asarray(observed_link_bps, dtype=float)
            scale = max(float(pred.max()) if pred.size else 0.0, 1.0)
            # ASSUMPTION: divergence relative to the link's prediction, ignoring links below 1 % of the busiest
            busy = np.maximum(pred, obs) > 0.01 * scale
            if busy.any() and (np.abs(obs - pred)[busy] / np.maximum(pred[busy], 0.01 * scale)).max() > \
                    self.divergence_rel:
                reasons.append("observed link loads diverge from the twin prediction")
        return RollbackCheck(bool(reasons), reasons)


def _rel(observed: float, predicted: float) -> float:
    return abs(observed - predicted) / max(abs(predicted), 1e-9)
