"""Algorithm 1 in the loop of the live stand (experiment 7 of ЗАПУСК.md, «Реагирование на стенде»).

The detector decides when to act: telemetry messages of the collector -> OnlinePipeline (twin (2.2)-(2.3),
ensemble, calibration (2.9), forecast residual (2.8)-(2.11), risk (2.12)-(2.13)) -> ResponseEngine (level-1
template or NSGA-II in the stand's twin state, selection (2.17), stability (2.18)) -> controller adapter
(Ryu REST on the stand). No scenario information reaches a decision: the scenario log only gives the run
origin (tick numbering, as for the collector) and the end of the warm-up (the loop is armed only after it).

Beyond `dtcg online-stand` (the same decisions on recorded runs, nothing installed) the loop
  * installs the decided policy (a new policy version on top of the one in force, as ResponseEngine does);
  * releases it -- rollback to version 0 -- when the hysteresis of (2.18) switches the response off
    (R⁻ below θ_off), subject to the dwell time and the rate limit of (2.18);
  * checks the rollback triggers of section 2.5 once per second outside the transient period, with the
    twin's label-free observations (legitimate throughput (1 − s_f)·bps_f, table fill, link loads) against
    the prediction of the policy in force (ResponseEngine.check_rollback);
  * level-1 templates expire by themselves (hard_timeout = template_timeout_s in the switches).

The same ClosedLoop object runs live (stand/scripts/closed_loop.py: sockets and wall clock) and on a recorded
run (replay_run: the run's snapshots and telemetry, simulated clock, dry-run adapter). With release and
rollback checks off, replay_run must give the decisions of `dtcg online-stand` on the same run and deadline:
that is the check of the wiring before the live series.
"""
from __future__ import annotations

import gzip
import json
import os
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..config import Config
from ..response.engine import ResponseEngine
from ..response.rules import rule_to_json
from ..response.stand_context import StandTwinState
from ..risk import locate_victim
from ..schema import CLASSES
from ..telemetry import TelemetryMessage
from ..topology import Topology
from .online import OnlinePipeline

CHECK_EVERY_S = 1.0      # rollback checks of section 2.5: once per second outside the transient period


class _Gated:
    """Context placeholder for a tick on which the responder answers from its gate (not armed, policy held):
    building the response context costs up to ~0.3 s on a busy stand and would not be used."""

    def __bool__(self) -> bool:
        return True


GATED = _Gated()


class TimedAdapter:
    """Controller adapter wrapper that records the wall-clock time of every call (REST call sent / answered)."""

    def __init__(self, inner):
        self.inner = inner
        self.calls: List[Dict[str, Any]] = []

    @property
    def current_version(self) -> int:
        return self.inner.current_version

    def _call(self, op: str, fn, *args, **meta):
        t = time.time()
        err = None
        try:
            return fn(*args)
        except Exception as exc:          # noqa: BLE001 -- recorded, then raised again
            err = str(exc)
            raise
        finally:
            self.calls.append(dict(op=op, t_sent=t, t_ack=time.time(), error=err, **meta))

    def install(self, rules, version: int) -> None:
        self._call("install", self.inner.install, rules, version, version=int(version), n_rules=len(rules))

    def rollback(self, to_version: int) -> None:
        self._call("rollback", self.inner.rollback, to_version, version=int(to_version))

    def take_calls(self) -> List[Dict[str, Any]]:
        out, self.calls = self.calls, []
        return out


class _Responder:
    def __init__(self, loop: "ClosedLoop"):
        self.loop = loop

    def __call__(self, ctx, level, now):
        return self.loop._respond(ctx, level, now)

    def observe(self, r_low: float, now: float) -> bool:
        return self.loop.engine.observe_risk(r_low, now)


class _Builder:
    def __init__(self, loop: "ClosedLoop"):
        self.loop = loop

    def __call__(self, tick, assessment):
        return self.loop._context(tick, assessment)

    def update_baseline(self, tick) -> None:
        self.loop._update_baseline(tick)


class ClosedLoop:
    def __init__(self, cfg: Config, topology: Topology, inventory: Dict[str, Any], members, scaler,
                 node_scale: Optional[np.ndarray], adapter, release: bool = True, rollback_checks=True):
        self.cfg = cfg
        self.topo = topology
        self.tick_s = cfg.telemetry.tick_ms / 1000.0
        self.deadline_s = cfg.twin.deadline_ms / 1000.0
        self.state = StandTwinState(inventory, topology)
        self.adapter = adapter if isinstance(adapter, TimedAdapter) else TimedAdapter(adapter)
        self.engine = ResponseEngine(cfg.response, self.adapter, seed=cfg.seed, theta_on=cfg.risk.theta_r)
        self.release_on = release
        # rollback checks of section 2.5: "on" -- a trigger rolls the policy back; "shadow" -- the triggers are
        # evaluated and their verdict logged (event rollback_shadow), nothing is rolled back; "off"
        self.rollback_mode = {True: "on", False: "off"}.get(rollback_checks, rollback_checks)
        if self.rollback_mode not in ("on", "shadow", "off"):
            raise ValueError(f"rollback_checks: {rollback_checks!r}")
        self.rollback_checks = self.rollback_mode != "off"
        self.armed = False
        self.hold_last: Optional[float] = None          # dwell gate of the decisions (as in online-stand)
        self.in_force: Optional[Dict[str, Any]] = None  # the policy in force: decision, threat, time
        self.last_check: Optional[float] = None
        self.last_baseline: Optional[float] = None
        self.queue: List[Tuple[float, TelemetryMessage]] = []
        self.events: List[Dict[str, Any]] = []
        self.node_scale = node_scale
        names = topology.node_names
        hosts = set(topology.hosts)
        self.host_idx = [i for i, nm in enumerate(names) if nm in hosts]
        self._threat: Optional[Tuple[Dict[str, float], str, Optional[str]]] = None
        self._tick = 0
        self.checks_deferred = 0                         # live: rollback checks put off while the loop was behind
        self.baseline_deferred = 0                       # live: profile updates put off while the loop was behind
        self._maintenance = True                         # this tick may run maintenance (profile, checks)
        self.pipe = OnlinePipeline(cfg, topology, scaler, members, node_scale, _Responder(self), _Builder(self))

    # ------------------------------------------------------------- inputs
    def on_snapshot(self, snap: Dict[str, Any]) -> None:
        self.state.feed(snap)

    def on_message(self, msg: TelemetryMessage, arrival_rel: float) -> None:
        """A telemetry message (times already relative to the run origin) that arrived at ``arrival_rel``."""
        if msg.tick >= 0:
            self.queue.append((float(arrival_rel), msg))

    def decision_time(self, tick: int) -> float:
        return (tick + 1) * self.tick_s + self.deadline_s

    # --------------------------------------------------------------- step
    def step(self, tick: int, checks: bool = True):
        """One tick of Algorithm 1 at its decision time; returns (StepResult, events of this tick).
        ``checks`` False (live, the loop is behind its deadline): a due rollback check and a due update of the
        twin's normal profile wait for the next tick on time -- decisions come first (with big flow tables one
        profile update costs up to ~0.2 s: the twin aggregates every entry)."""
        self._tick = tick
        self.events = []
        self._maintenance = checks
        dec = self.decision_time(tick) + 1e-9 * self.tick_s
        due = [m for a, m in self.queue if a <= dec and m.tick <= tick]
        if due:
            keep = set(id(m) for m in due)
            self.queue = [(a, m) for a, m in self.queue if id(m) not in keep]
        now = tick * self.tick_s
        r = self.pipe.step(tick, due, now=now)
        if self.in_force is not None and self.armed:
            st = self.engine.stability
            if self.release_on and not st.active:
                ok, why = st.can_change(now)
                if ok:
                    self._release(now, f"hysteresis (2.18): R⁻ below θ_off = {st.theta_off:.3f}")
            elif self.rollback_checks and not st.is_transient(now) and \
                    (self.last_check is None or now - self.last_check >= CHECK_EVERY_S):
                if checks:
                    self.last_check = now
                    self._check_rollback(now)
                else:
                    self.checks_deferred += 1
        for c in self.adapter.take_calls():
            self.events.append(dict(event="rest", tick=tick, **c))
        return r, self.events

    # ---------------------------------------------------------- callbacks
    def _context(self, tick: int, a):
        now = tick * self.tick_s
        if not self.armed or (self.hold_last is not None and now - self.hold_last < self.cfg.response.dwell_s):
            return GATED         # _respond answers from its gate before it reads a context (same decision)
        if not self.state.ready():
            return None
        victim = a.victim
        if a.top_class == "DDoS" and victim not in self.topo.hosts:
            victim = self.host_victim()
        risks = dict(a.risks)
        ctx, _ = self.state.context(risks, a.top_class, victim, tick=tick)
        for f in ctx.flows:          # no labels reach the live loop
            f.is_attack = None
        self._threat = (risks, a.top_class, victim)
        return ctx

    def host_victim(self) -> Optional[str]:
        r = getattr(self.pipe, "last_node_residual", None)
        return None if r is None else locate_victim(r, self.topo.node_names, self.node_scale, candidates=self.host_idx)

    def _update_baseline(self, tick: int) -> None:
        t = tick * self.tick_s
        if self.state.ready() and (self.last_baseline is None or t - self.last_baseline >= 0.3) \
                and not self._maintenance:
            self.baseline_deferred += 1                  # the profile (EWMA) catches up with the next update (alpha from Δt)
            return
        if self.state.ready() and (self.last_baseline is None or t - self.last_baseline >= 0.3):
            self.state.update_baseline()
            self.last_baseline = t

    def _respond(self, ctx, level: int, now: float) -> Dict[str, Any]:
        if not self.armed:
            return dict(applied=False, reason="not armed (warm-up)", n_rules=0, synthesis_ms=None, level=level)
        # (2.18): a policy is held at least dwell_s; no new decision while it is held (as online-stand)
        if self.hold_last is not None and now - self.hold_last < self.cfg.response.dwell_s:
            return dict(applied=False, reason="policy held (2.18)", n_rules=0, synthesis_ms=None, level=level)
        self.hold_last = now
        t_wall = time.time()
        d = self.engine.respond(ctx, level, now)
        rules = list(getattr(d, "rules", []) or [])
        if d.applied:
            self.in_force = dict(decision=d, threat=self._threat, t=now, version=d.version)
        risks, cls, victim = self._threat if self._threat else ({}, ctx.attack_class, ctx.victim)
        self.events.append(dict(
            event="response", tick=self._tick, now=now, t_wall=t_wall, level=level, applied=bool(d.applied),
            version=d.version, note=d.note, reason=d.reason, synthesis_ms=d.synthesis_ms, attack_class=cls,
            victim=victim, risks=risks, rules=[rule_to_json(x) for x in rules], objectives=d.objectives,
            prediction={k: v for k, v in (d.prediction or {}).items() if k in ("violation", "legit_bps", "tcam_fill")},
            context=dict(legit_demand_mbps=ctx.legit_demand_bps / 1e6,
                         fill={s: [st.tcam_used, st.tcam_capacity] for s, st in ctx.switches.items()},
                         suspects=list(ctx.suspects), n_flows=len(ctx.flows))))
        return dict(applied=bool(d.applied), reason=d.reason, note=d.note, n_rules=len(rules),
                    synthesis_ms=d.synthesis_ms, level=level, version=d.version)

    def _release(self, now: float, why: str) -> None:
        version = self.adapter.current_version
        err = None
        try:
            self.adapter.rollback(0)
        except Exception as exc:          # noqa: BLE001
            err = str(exc)
        self.engine.stability.record_change(now)
        self.engine.safe_version = 0
        self.events.append(dict(event="release", tick=self._tick, now=now, from_version=version, reason=why,
                                error=err, held_s=None if self.in_force is None else now - self.in_force["t"]))
        self.in_force = None

    def _check_rollback(self, now: float) -> None:
        f = self.in_force
        if f is None or f["threat"] is None or not self.state.ready():
            return
        risks, cls, victim = f["threat"]
        ctx, _ = self.state.context(dict(risks), cls, victim, tick=self._tick)
        legit = float(sum((1.0 - fl.suspicion) * fl.bps for fl in ctx.flows))
        fill = [st.tcam_used / max(st.tcam_capacity, 1) for st in ctx.switches.values()]
        links = [l.load_bps for l in ctx.links]
        before = self.adapter.current_version
        if self.rollback_mode == "shadow":
            last = next((d for d in reversed(self.engine.history) if d.applied), None)
            if last is None or self.engine.stability.is_transient(now):
                return
            pred = last.prediction or {}
            chk = self.engine.monitor.check(
                legit_demand_bps=ctx.legit_demand_bps, observed_legit_bps=legit, observed_tcam_fill=fill,
                predicted_violation=float(pred.get("violation", 0.0)), predicted_legit_bps=pred.get("legit_bps"),
                predicted_link_bps=pred.get("link_bps"), observed_link_bps=links)
            if chk.rollback:
                self.events.append(dict(event="rollback_shadow", tick=self._tick, now=now, version=before,
                                        reasons=chk.reasons, observed_legit_mbps=legit / 1e6,
                                        demand_mbps=ctx.legit_demand_bps / 1e6, max_fill=max(fill) if fill else None))
            return
        chk = self.engine.check_rollback(ctx, legit, fill, links, now=now)
        if chk.rollback:
            after = self.adapter.current_version
            self.events.append(dict(event="rollback", tick=self._tick, now=now, from_version=before, to_version=after,
                                    reasons=chk.reasons, observed_legit_mbps=legit / 1e6,
                                    demand_mbps=ctx.legit_demand_bps / 1e6, max_fill=max(fill) if fill else None))
            if after == 0:
                self.in_force = None
            else:
                last = next((d for d in reversed(self.engine.history) if d.applied), None)
                self.in_force = None if last is None else dict(decision=last, threat=f["threat"], t=now, version=after)

    def shutdown(self) -> List[Dict[str, Any]]:
        """End of the run: remove every response version (nothing is left installed)."""
        self.events = []
        if self.adapter.current_version != 0:
            try:
                self.adapter.rollback(0)
            except Exception as exc:      # noqa: BLE001
                self.events.append(dict(event="shutdown_error", error=str(exc)))
        for c in self.adapter.take_calls():
            self.events.append(dict(event="rest", tick=self._tick, **c))
        return self.events


def decision_row(tick: int, r, loop: ClosedLoop, label: Optional[str] = None) -> Dict[str, Any]:
    a = r.assessment
    resp = r.response or {}
    row = dict(tick=tick, status=r.status, freshness=round(r.freshness, 4),
               pred=None if r.probs is None else CLASSES[int(np.argmax(r.probs))],
               p_max=None if r.probs is None else round(float(r.probs.max()), 4), u=round(r.u, 4),
               anomaly=int(r.anomaly), victim=None if a is None else a.victim, victim_host=loop.host_victim(),
               R=None if a is None else round(a.R, 4), R_low=None if a is None else round(a.R_low, 4),
               top_class=None if a is None else a.top_class, level=None if a is None else a.level,
               action=None if a is None else a.action, blocked=None if a is None else int(a.blocked),
               response_applied=resp.get("applied"), response_reason=resp.get("reason"),
               response_note=resp.get("note"), response_rules=resp.get("n_rules"),
               synthesis_ms=resp.get("synthesis_ms"), hysteresis_active=int(loop.engine.stability.active),
               policy_version=loop.adapter.current_version, armed=int(loop.armed),
               latency_total_ms=round(r.latency_ms.get("total", np.nan), 3),
               latency_model_ms=round(r.latency_ms.get("model", np.nan), 3),
               latency_response_ms=round(r.latency_ms.get("response", np.nan), 3))
    if label is not None:
        row["label"] = label
    return row


# ------------------------------------------------------------------ models
def load_detector(cfg: Config, models_root: str):
    """(members, scaler, node normal scale) of the trained DT-CATGARD ensemble under ``models_root``
    (runs/<data set>: dtcatgard/seed_*, common/scaler.json)."""
    from pathlib import Path
    from ..data.windows import Scaler
    from .online import load_members, node_normal_scale
    root = Path(models_root)
    scaler = Scaler.from_dict(json.loads((root / "common" / "scaler.json").read_text()))
    members = load_members(cfg, root, cfg.ensemble.size)
    if not members:
        raise SystemExit(f"no trained DT-CATGARD models under {root}")
    return members, scaler, node_normal_scale(root)


# ------------------------------------------------------------------ replay
def replay_run(cfg: Config, run_dir: str, models_root: str, release: bool = True, rollback_checks: bool = True,
               arm_from_start: bool = False, log: Callable[[str], None] = print):
    """The live loop on a recorded run with the dry-run adapter and a simulated clock: snapshots fed by their
    timestamps up to the end of each tick (as online-stand), telemetry offered by its arrival time (as
    offer_schedule). ``arm_from_start``: decide from the first tick, as online-stand does (for the comparison);
    live, the loop is armed at the end of the warm-up. Returns (decisions DataFrame, events)."""
    import pandas as pd
    import torch
    from ..data.build import make_topology
    from ..data.stand import labels_from_scenario, read_messages, read_scenario
    from ..experiments.response_stand import inventory_for
    from ..response.adapter import DryRunAdapter
    torch.set_num_threads(1)
    events = read_scenario(os.path.join(run_dir, "scenario.jsonl"))
    start = next(e for e in events if e["event"] == "run_start")
    warm = [e["t"] for e in events if e["event"] == "warmup_end"]
    t0 = float(start["t"])
    topo_name = start.get("topology") or "fig3_1"
    topo = make_topology(topo_name)
    members, scaler, node_scale = load_detector(cfg, models_root)
    loop = ClosedLoop(cfg, topo, inventory_for(topo_name, cfg.data.generator.tcam_capacity), members, scaler,
                      node_scale, DryRunAdapter(), release=release, rollback_checks=rollback_checks)
    tel = os.path.join(run_dir, "run_replay.jsonl")
    if not os.path.exists(tel):
        tel = os.path.join(run_dir, "run.jsonl")
    msgs = read_messages(tel)
    for m in msgs:
        m.timestamp -= t0
        m.received_at -= t0
    msgs = sorted((m for m in msgs if m.tick >= 0), key=lambda m: m.received_at)
    n = max(m.tick for m in msgs) + 1
    labels = labels_from_scenario(events, t0 + (np.arange(n) + 1) * loop.tick_s)
    warm_tick = int(np.ceil((warm[0] - t0) / loop.tick_s)) if warm else 0
    fh = gzip.open(os.path.join(run_dir, "snapshots.jsonl.gz"), "rt", encoding="utf-8")
    pending_line = None
    mi = 0
    rows, all_events = [], []
    for t in range(n):
        if t == (0 if arm_from_start else warm_tick):
            loop.armed = True
        t_end = t0 + (t + 1) * loop.tick_s
        while True:
            line = pending_line if pending_line is not None else fh.readline()
            pending_line = None
            if not line:
                break
            d = json.loads(line)
            snap = d.get("snapshot", d)
            if float(snap["timestamp"]) > t_end:
                pending_line = line
                break
            loop.on_snapshot(snap)
        dec = loop.decision_time(t) + 1e-9 * loop.tick_s
        while mi < len(msgs) and msgs[mi].received_at <= dec:
            loop.on_message(msgs[mi], msgs[mi].received_at)
            mi += 1
        r, ev = loop.step(t)
        all_events.extend(ev)
        if t >= warm_tick:
            rows.append(decision_row(t, r, loop, label=CLASSES[int(labels[t])]))
    fh.close()
    log(f"replay {os.path.basename(run_dir.rstrip('/'))}: {len(rows)} ticks, {sum(e['event'] == 'response' for e in all_events)} "
        f"decisions, {sum(1 for e in all_events if e['event'] == 'response' and e['applied'])} applied, "
        f"{sum(e['event'] == 'release' for e in all_events)} releases, "
        f"{sum(e['event'] == 'rollback' for e in all_events)} rollbacks, "
        f"{sum(e['event'] == 'rollback_shadow' for e in all_events)} rollback verdicts in shadow mode")
    return pd.DataFrame(rows), all_events


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Check of the wiring on recorded runs: python -m dt_catgard.pipeline.closed_loop --replay runs/stand/v2/r30 ..."""
    import argparse
    import pandas as pd
    from ..config import load_config
    ap = argparse.ArgumentParser(description="closed loop of Algorithm 1 on a recorded run (dry run, simulated clock)")
    ap.add_argument("--replay", nargs="+", required=True, help="recorded run directories")
    ap.add_argument("--config", default="configs/stand.yaml")
    ap.add_argument("--models-root", required=True, help="runs/<data set> with dtcatgard/seed_* and common/")
    ap.add_argument("--no-release", action="store_true")
    ap.add_argument("--no-rollback-checks", action="store_true")
    ap.add_argument("--rollback-shadow", action="store_true", help="evaluate the rollback triggers, log, do not act")
    ap.add_argument("--arm-from-start", action="store_true", help="decide from the first tick (as online-stand)")
    ap.add_argument("--compare", default=None, help="online-stand out directory with decisions_<run>.csv.gz")
    ap.add_argument("--out", default=None, help="directory for decisions_<run>.csv.gz and events_<run>.jsonl")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    for run_dir in args.replay:
        name = os.path.basename(run_dir.rstrip("/"))
        mode = "off" if args.no_rollback_checks else ("shadow" if args.rollback_shadow else "on")
        df, ev = replay_run(cfg, run_dir, args.models_root, release=not args.no_release,
                            rollback_checks=mode, arm_from_start=args.arm_from_start)
        if args.out:
            os.makedirs(args.out, exist_ok=True)
            df.to_csv(os.path.join(args.out, f"decisions_{name}.csv.gz"), index=False, compression="gzip")
            with open(os.path.join(args.out, f"events_{name}.jsonl"), "w", encoding="utf-8") as fh:
                for e in ev:
                    fh.write(json.dumps(e, default=str) + "\n")
        if args.compare:
            ref = pd.read_csv(os.path.join(args.compare, f"decisions_{name}.csv.gz"))
            m = df.merge(ref, on="tick", suffixes=("", "_ref"))
            for col in ("pred", "level", "action", "blocked", "response_applied"):
                a, b = m[col].astype(str), m[col + "_ref"].astype(str)
                print(f"  {name} {col}: {int((a == b).sum())} of {len(m)} ticks equal"
                      + ("" if (a == b).all() else f"; first difference at tick {int(m.tick[a != b].iloc[0])}"))
            for col in ("R", "R_low", "u"):
                d = (m[col].astype(float) - m[col + "_ref"].astype(float)).abs()
                print(f"  {name} {col}: max |diff| {float(d.max()):.2e}")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
