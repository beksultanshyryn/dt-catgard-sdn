"""Response engine: Algorithm 1, response part (sections 2.4-2.5).

    level 1 (R ≥ θ_high)        → pre-verified template, installed with a hold timer;
    level 2 (θ_R ≤ R < θ_high)  → candidates → NSGA-II in the twin → knee (2.17) of the
                                  admissible policies → re-verification on the current
                                  twin version → apply;
    level 0 (R < θ_R)           → log only.
If no feasible policy exists, no automatic action is taken (Algorithm 1, line 14).
If no policy of the front is admissible -- none lowers the predicted residual risk
below that of the empty policy by more than the twin's resolution (nsga2.admissibility;
a flat front) -- the level-1 template of the class is taken when it verifies and is
itself admissible; else nothing is installed and the operator is alerted. The
outcome is in ResponseDecision.note. The thresholds are applied by the caller,
which passes the level.

Before anything is applied the StabilityController is consulted (dwell time and
rate limit of (2.18)); the policy version is recorded by the adapter before the
rules are installed, and `check_rollback` rolls back to the last safe version
when a trigger of RollbackMonitor fires.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..config import ResponseCfg, RiskCfg
from .adapter import AdapterError, ControllerAdapter
from .candidates import generate_candidates
from .context import ResponseContext, Rule
from .evaluator import Evaluation, PolicyEvaluator, policy_rules
from .nsga2 import NOTE_KNEE, NOTE_NO_ADMISSIBLE, NSGA2Result, restore_effect, run_nsga2
from .stability import RollbackCheck, RollbackMonitor, StabilityController
from .templates import select_template

LOG_ONLY, TEMPLATE, SYNTHESIS = 0, 1, 2
# ResponseDecision.note of a level-2 decision (what the selection came to)
NOTE_TEMPLATE_FALLBACK = "template fallback"
NOTE_NO_CANDIDATES, NOTE_NO_FEASIBLE, NOTE_REVERIFY_FAILED = "no candidates", "no feasible policy", "re-verification failed"


@dataclass
class ResponseDecision:
    level: int
    rules: List[Rule]
    objectives: Dict[str, float]           # f1..f4 of the selected policy (predicted by the twin)
    feasible: bool
    synthesis_ms: float                    # selection / synthesis time incl. verification (perf_counter)
    applied: bool
    reason: str
    version: Optional[int] = None          # policy version written to the controller (if applied)
    pareto: List[List[float]] = field(default_factory=list)
    hv_history: List[float] = field(default_factory=list)
    prediction: Dict[str, Any] = field(default_factory=dict)   # twin prediction used by the rollback check
    note: str = ""                         # level 2: "knee" | "template fallback" | "no admissible policy" |
                                           # "no feasible policy" | "no candidates" | "re-verification failed";
                                           # level 1: "template"; level 0: "log"


class ResponseEngine:
    """Risk-aware response of DT-CATGARD.

    ``theta_on`` is θ_R of the risk thresholds (default RiskCfg.theta_r); it is used
    only for the hysteresis of `observe_risk`.
    """

    def __init__(self, cfg: ResponseCfg, adapter: ControllerAdapter, seed: int = 0,
                 theta_on: Optional[float] = None):
        self.cfg = cfg
        self.adapter = adapter
        self.seed = seed
        self.stability = StabilityController(cfg, RiskCfg().theta_r if theta_on is None else theta_on)
        self.monitor = RollbackMonitor(cfg)
        self.safe_version: int = adapter.current_version
        self.history: List[ResponseDecision] = []
        self._calls = 0

    # -------------------------------------------------------------- public
    def observe_risk(self, risk: float, now: float) -> bool:
        """Feed R(t) each tick (σ_R estimate, hysteresis); True while a response should be active."""
        return self.stability.observe(risk, now)

    def respond(self, ctx: ResponseContext, level: int, now: float) -> ResponseDecision:
        """Decide (and, if admissible, apply) the response for ``ctx`` at time ``now`` (s)."""
        self._calls += 1
        if level <= LOG_ONLY:
            decision = ResponseDecision(LOG_ONLY, [], {}, True, 0.0, False, "R < theta_R: log only", note="log")
        elif level == TEMPLATE:
            decision = self._level1(ctx)
        else:
            decision = self._level2(ctx)
        if decision.feasible and decision.rules and level > LOG_ONLY:
            self._apply(decision, now)
        self.history.append(decision)
        return decision

    def check_rollback(self, ctx: ResponseContext, observed_legit_bps: float,
                       observed_tcam_fill: Sequence[float], observed_link_bps: Optional[Sequence[float]] = None,
                       now: Optional[float] = None) -> RollbackCheck:
        """Compare observations with the twin prediction of the last applied policy; roll back
        to the recorded safe version if a trigger fires. ``observed_link_bps`` is aligned with
        ctx.links. Telemetry of the transient period is not judged (2.18)."""
        last = next((d for d in reversed(self.history) if d.applied), None)
        # ASSUMPTION: observations of the transient period after a change are flagged (2.18) and are
        # not judged either, so the rollback check does not react to the switching transient itself
        if last is None or (now is not None and self.stability.is_transient(now)):
            return RollbackCheck(False, [])
        pred = last.prediction
        check = self.monitor.check(
            legit_demand_bps=ctx.legit_demand_bps, observed_legit_bps=observed_legit_bps,
            observed_tcam_fill=observed_tcam_fill, predicted_violation=float(pred.get("violation", 0.0)),
            predicted_legit_bps=pred.get("legit_bps"), predicted_link_bps=pred.get("link_bps"),
            observed_link_bps=observed_link_bps)
        if check.rollback:
            self.adapter.rollback(self.safe_version)
            last.applied = False
            last.reason += "; rolled back: " + "; ".join(check.reasons)
            if now is not None:
                self.stability.record_change(now)
        return check

    # ------------------------------------------------------------- levels
    def _level1(self, ctx: ResponseContext) -> ResponseDecision:
        t0 = time.perf_counter()
        tpl = select_template(ctx, self.cfg)
        objectives, prediction = {}, {}
        if tpl.rules:
            ev = PolicyEvaluator(ctx, tpl.rules, self.cfg, seed=self.seed)
            res = ev.evaluate(np.ones((1, ev.m), dtype=bool), replay=False)
            objectives, prediction = res.objectives(0), _prediction(res, 0)
        ms = 1000.0 * (time.perf_counter() - t0)
        return ResponseDecision(TEMPLATE, tpl.rules, objectives, tpl.verified, ms, False,
                                f"template {ctx.attack_class}: {tpl.reason} (selection {tpl.select_ms:.2f} ms)",
                                prediction=prediction, note="template")

    def _level2(self, ctx: ResponseContext) -> ResponseDecision:
        t0 = time.perf_counter()
        cands = generate_candidates(ctx, max_candidates=getattr(self.cfg, "max_candidates", 40))
        if not cands:
            return ResponseDecision(SYNTHESIS, [], {}, False, 1000.0 * (time.perf_counter() - t0), False,
                                    "no candidate rules for the suspected attack", note=NOTE_NO_CANDIDATES)
        ev = PolicyEvaluator(ctx, cands, self.cfg, seed=self.seed + self._calls)
        res = run_nsga2(ev, self.cfg, seed=self.seed + self._calls)
        rules, note, reason, check, ok = level2_selection(ctx, self.cfg, ev, res, cands, seed=self.seed + 7919 * self._calls)
        ms = 1000.0 * (time.perf_counter() - t0)
        return ResponseDecision(SYNTHESIS, rules, check.objectives(0) if check is not None else {}, ok, ms, False, reason,
                                pareto=res.pareto_F.tolist(), hv_history=res.hv_history,
                                prediction=_prediction(check, 0) if check is not None else {}, note=note)

    # -------------------------------------------------------------- apply
    def _apply(self, decision: ResponseDecision, now: float) -> None:
        allowed, why = self.stability.can_change(now)
        if not allowed:
            decision.reason += f"; not applied ({why})"
            return
        # ASSUMPTION: versions are consecutive integers; the version in force before a change is the
        # recorded safe version a rollback returns to
        version = self.adapter.current_version + 1
        self.safe_version = self.adapter.current_version
        try:
            self.adapter.install(decision.rules, version)
        except AdapterError as exc:
            decision.reason += f"; installation failed ({exc}), rolled back to version {self.safe_version}"
            self.adapter.rollback(self.safe_version)
            return
        decision.applied, decision.version = True, version
        self.stability.record_change(now)


def level2_selection(ctx: ResponseContext, cfg: ResponseCfg, ev: PolicyEvaluator, res: NSGA2Result,
                     cands: Sequence[Rule], seed: int = 0, reverify: bool = True
                     ) -> Tuple[List[Rule], str, str, Optional[Evaluation], bool]:
    """(rules, note, reason, evaluation, admissible) of the level-2 selection on an NSGA-II result ``res``
    of the evaluator ``ev`` over ``cands``: the knee (2.17) of the admissible part of the front, pruned to
    the rules that act (active_mask) and, with ``reverify``, re-verified on a fresh evaluator of the current
    twin version (borderline policies by packet replay; the knee is not applied if it fails); without an
    admissible policy the level-1 template of the class, when it verifies (select_template) and is itself
    admissible (its predicted f1 below R0 by more than delta_R; as at level 1 the verification of the
    template decides, its objectives are reported); else no rules: the operator is alerted. The evaluation
    is None when nothing is selected; ``admissible`` says whether the rules may be applied."""
    if res.knee is not None:
        rules = policy_rules(ev.active_mask(res.X[res.knee]), cands)
        if not reverify:
            return rules, NOTE_KNEE, "knee of the admissible front", \
                ev.evaluate(res.X[res.knee][None, :], replay=False), True
        ver = PolicyEvaluator(ctx, rules, cfg, seed=seed)
        check = ver.evaluate(np.ones((1, ver.m), dtype=bool), replay=True)
        if not bool(check.feasible[0]):
            return [], NOTE_REVERIFY_FAILED, \
                f"knee policy failed re-verification (violation {check.violation[0]:.3g}): no automatic action", \
                check, False
        return rules, NOTE_KNEE, ("knee policy re-verified" if rules else "knee policy is empty: no action needed"), \
            check, True
    if res.note != NOTE_NO_ADMISSIBLE:
        return [], NOTE_NO_FEASIBLE, "no feasible policy: no automatic action (Algorithm 1, line 14)", None, False
    tpl = select_template(ctx, cfg)
    if tpl.verified and tpl.rules:
        tv = PolicyEvaluator(ctx, tpl.rules, cfg, seed=seed)
        check = tv.evaluate(np.ones((1, tv.m), dtype=bool), replay=reverify)
        r0 = res.r0 if res.r0 is not None else float(tv.evaluate(np.zeros((1, tv.m), dtype=bool), replay=False).F[0, 0])
        delta = res.delta_r if res.delta_r is not None else float(tv.resolution()[0])
        if r0 - float(check.F[0, 0]) > delta or bool(restore_effect(tv, np.ones((1, tv.m), dtype=bool))[0]):
            return list(tpl.rules), NOTE_TEMPLATE_FALLBACK, \
                f"no admissible policy on the front ({res.n_admissible} of {len(res.pareto_idx)}): level-1 template " \
                f"{ctx.attack_class} ({tpl.reason}), predicted residual risk {100.0 * check.F[0, 0] / max(r0, 1e-12):.1f} %", \
                check, True
        why = f"template {ctx.attack_class} predicts no resolvable effect"
    else:
        why = f"template {ctx.attack_class} not verified ({tpl.reason})"
    return [], NOTE_NO_ADMISSIBLE, f"no admissible policy: alert the operator ({why})", None, False


def _prediction(ev, i: int) -> Dict[str, Any]:
    return {"violation": float(ev.violation[i]), "legit_bps": float(ev.legit_bps[i]),
            "link_bps": ev.link_load[i].tolist(), "tcam_fill": ev.tcam_fill[i].tolist()}
