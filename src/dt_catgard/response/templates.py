"""Level-1 response: pre-verified templates (section 2.4, Algorithm 1).

For R ≥ θ_high there is no time for synthesis: a template is taken from a small
library keyed by the attack class, instantiated for (victim, suspects, ingress
switches) and installed with a hold timer (hard_timeout = template_timeout_s).
Selection is a dictionary lookup plus a quick verification (hard conflicts with
installed rules and the TCAM bound (2.16)); it must take far less than one
telemetry interval (100 ms) — `TemplateResult.select_ms` is measured with
time.perf_counter.

ASSUMPTION: the contents of the library (the dissertation names templates but
does not list them):
  * DDoS                — drop suspect → victim at the suspect's ingress switch
                          (spoofed sources: match on the ingress port);
  * FlowTableSaturation — wildcard drop of everything from the suspect at its ingress;
  * ControlPlaneFlood   — meter TEMPLATE_MISS_METER_PPS on table-miss traffic from
                          the suspect's ingress port;
  * PolicyViolation     — restore_policy at every switch holding unauthorised rules,
                          and drop suspect → victim at the victim's edge switch.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

from ..config import ResponseCfg
from .context import ResponseContext, Rule
from .rules import (PRIO_MISS_METER, PRIO_TEMPLATE, RESTORE_POLICY, TEMPLATE_MISS_METER_PPS,  # noqa: F401
                    hard_conflict, is_spoofed, physical_source)

TEMPLATE_COOKIE_BASE = 0xD7C70000   # ASSUMPTION: cookie namespace of template rules


@dataclass
class TemplateResult:
    attack_class: str
    rules: List[Rule]
    verified: bool
    reason: str
    select_ms: float                                  # lookup + instantiation + verification
    removed_conflicting: List[Rule] = field(default_factory=list)


def _spoofing_ports(ctx: ResponseContext) -> set:
    return {physical_source(f) for f in ctx.flows if is_spoofed(f) and f.path}


def _ingress(ctx: ResponseContext, host: str) -> Optional[str]:
    try:
        sw = ctx.topology.attached_switch(host)
    except (KeyError, ValueError):
        return None
    return sw if sw in ctx.switches else None


def _ddos(ctx: ResponseContext, timeout: float) -> List[Rule]:
    spoof = _spoofing_ports(ctx)
    out = []
    for s in ctx.suspects:
        sw = _ingress(ctx, s)
        if sw is None:
            continue
        if s in spoof:
            match = {"in_port": s} if ctx.victim is None else {"in_port": s, "dst": ctx.victim}
        else:
            match = {"src": s} if ctx.victim is None else {"src": s, "dst": ctx.victim}
        out.append(Rule(sw, match, "drop", PRIO_TEMPLATE, hard_timeout=timeout, origin="template",
                        note="L1 DDoS: drop suspect -> victim at ingress"))
    return out


def _saturation(ctx: ResponseContext, timeout: float) -> List[Rule]:
    spoof = _spoofing_ports(ctx)
    out = []
    for s in ctx.suspects:
        sw = _ingress(ctx, s)
        if sw is not None:
            match = {"in_port": s} if s in spoof else {"src": s}
            out.append(Rule(sw, match, "drop", PRIO_TEMPLATE, hard_timeout=timeout, origin="template",
                            note="L1 flow-table saturation: wildcard drop of the suspect at ingress"))
    return out


def _control_flood(ctx: ResponseContext, timeout: float) -> List[Rule]:
    out = []
    for s in ctx.suspects:
        sw = _ingress(ctx, s)
        if sw is not None:
            out.append(Rule(sw, {"in_port": s}, "meter", PRIO_MISS_METER, rate_limit_pps=TEMPLATE_MISS_METER_PPS,
                            hard_timeout=timeout, origin="template",
                            note="L1 control-plane flood: meter table-miss traffic of the port"))
    return out


def _policy_violation(ctx: ResponseContext, timeout: float) -> List[Rule]:
    out = [Rule(sw, {}, RESTORE_POLICY, 0, hard_timeout=timeout, origin="template",
                note="L1 policy violation: restore the approved policy version")
           for sw in sorted({r.switch for r in ctx.installed_rules if not r.authorised})]
    edge = _ingress(ctx, ctx.victim) if ctx.victim else None
    if edge is not None:
        for s in ctx.suspects:
            out.append(Rule(edge, {"src": s, "dst": ctx.victim}, "drop", PRIO_TEMPLATE, hard_timeout=timeout,
                            origin="template", note="L1 policy violation: drop the forbidden pair"))
    return out


TEMPLATE_LIBRARY: Dict[str, Callable[[ResponseContext, float], List[Rule]]] = {
    "DDoS": _ddos,
    "FlowTableSaturation": _saturation,
    "ControlPlaneFlood": _control_flood,
    "PolicyViolation": _policy_violation,
}


def select_template(ctx: ResponseContext, cfg: ResponseCfg) -> TemplateResult:
    """Look up and verify the level-1 template for ctx.attack_class (time measured)."""
    t0 = time.perf_counter()
    build = TEMPLATE_LIBRARY.get(ctx.attack_class)
    if build is None:
        return TemplateResult(ctx.attack_class, [], False, f"no template for class {ctx.attack_class!r}",
                              1000.0 * (time.perf_counter() - t0))
    rules = build(ctx, cfg.template_timeout_s)
    for i, r in enumerate(rules):
        r.cookie = TEMPLATE_COOKIE_BASE + i
    # verification 1: no hard conflict with installed rules (a conflicting rule is left out)
    alive = [r for r in ctx.installed_rules if r.authorised or not any(
        t.action == RESTORE_POLICY and t.switch == r.switch for t in rules)]
    keep, removed = [], []
    for r in rules:
        (removed if any(hard_conflict(r, i) for i in alive) else keep).append(r)
    # verification 2: TCAM bound (2.16) on every switch
    added: Dict[str, int] = {}
    for r in keep:
        delta = -sum(1 for i in ctx.installed_rules if not i.authorised and i.switch == r.switch) \
            if r.action == RESTORE_POLICY else 1
        added[r.switch] = added.get(r.switch, 0) + delta
    over = [s for s, d in added.items()
            if ctx.switches[s].tcam_used + d > cfg.rho * ctx.switches[s].tcam_capacity and d > 0]
    if not keep:
        verified, reason = False, "template is empty after verification (no suspect / all rules conflict)"
    elif over:
        verified, reason = False, f"TCAM bound rho*C exceeded at {over}"
    else:
        verified, reason = True, "ok"
    return TemplateResult(ctx.attack_class, keep, verified, reason, 1000.0 * (time.perf_counter() - t0), removed)
