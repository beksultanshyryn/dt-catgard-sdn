"""Algorithm 1 end to end: telemetry -> twin -> window -> both heads -> calibration
-> risk -> response, tick by tick.

  step 3   validate message, update the twin (2.2), freshness (2.3)
  step 4   window W_t of the last T ticks, normalised with the stored scaler
  step 5-6 encoder once, class head with temperature (2.9), forecast head; the
           forecast made τ ticks ago is compared with the current observation,
           residual (2.8) > ε (2.10) -> anomaly flag
  step 7-8 ensemble spread u_t, victim asset, risk (2.12)-(2.13)
  step 9+  R >= θ_high -> level-1 template; θ_R <= R < θ_high -> NSGA-II in the
           twin; below the freshness limit -> alert only; otherwise log

`run_online_demo` replays one synthetic run (regenerated with its seed, so it is
the same run as in the data set) through the pipeline with the trained models
and writes decisions.csv and summary.json.
"""
from __future__ import annotations

import json
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

from ..calibration.metrics import softmax
from ..config import Config
from ..data.windows import Scaler
from ..models.detector import DTCatGard, forecast_residual
from ..risk import RiskAssessment, RiskModel, ensemble_uncertainty, locate_victim
from ..schema import CLASSES, EDGE_HEAVY_TAILED, NODE_HEAVY_TAILED
from ..telemetry import TelemetryMessage, TickRecord
from ..topology import Topology
from ..twin import DigitalTwin
from ..utils.repro import write_json


@dataclass
class Member:
    model: DTCatGard
    temperature: float
    epsilon: float


@dataclass
class StepResult:
    tick: int
    status: str
    freshness: float
    probs: Optional[np.ndarray] = None
    u: float = 0.0
    residual: Optional[float] = None
    anomaly: bool = False
    assessment: Optional[RiskAssessment] = None
    response: Optional[Dict] = None
    latency_ms: Dict[str, float] = field(default_factory=dict)


class OnlinePipeline:
    def __init__(self, cfg: Config, topology: Topology, scaler: Scaler, members: Sequence[Member],
                 node_normal_scale: Optional[np.ndarray] = None,
                 responder: Optional[Callable] = None, context_builder: Optional[Callable] = None):
        self.cfg = cfg
        self.topology = topology
        self.scaler = scaler
        self.members = list(members)
        self.twin = DigitalTwin(topology, cfg.twin, tick_s=cfg.telemetry.tick_ms / 1000.0)
        self.risk = RiskModel(cfg.risk, cfg.twin, topology)
        self.T, self.tau = cfg.telemetry.window, cfg.telemetry.horizon
        self.buf_node: deque = deque(maxlen=self.T)
        self.buf_edge: deque = deque(maxlen=self.T)
        self.buf_fresh: deque = deque(maxlen=self.T)
        self.pending: Dict[int, List[Dict[str, torch.Tensor]]] = {}
        self.edge_index = torch.from_numpy(topology.edge_index())
        self.node_normal_scale = node_normal_scale
        self.responder = responder
        self.context_builder = context_builder
        self.last_anomaly = False
        self.last_victim: Optional[str] = None
        self.last_node_residual: Optional[np.ndarray] = None   # per-node forecast residual, mean over members

    def _normalise(self, rec: TickRecord) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        sc = self.scaler
        def tr(x, m, mu, sd, heavy):
            y = x.astype(np.float32).copy()
            if sc.signed_log:
                y[..., heavy] = np.sign(y[..., heavy]) * np.log1p(np.abs(y[..., heavy]))
            z = (y - mu) / sd
            if sc.clip:
                z = np.clip(z, -sc.clip, sc.clip)
            return np.where(m, z, 0.0).astype(np.float32)
        zn = tr(rec.node_x, rec.node_mask, sc.node_mu, sc.node_sd, NODE_HEAVY_TAILED)
        ze = tr(rec.edge_x, rec.edge_mask, sc.edge_mu, sc.edge_sd, EDGE_HEAVY_TAILED)
        return zn, rec.node_mask.astype(np.float32), ze, rec.edge_mask.astype(np.float32)

    @torch.no_grad()
    def step(self, tick: int, messages: Sequence[TelemetryMessage] = (), now: Optional[float] = None) -> StepResult:
        lat: Dict[str, float] = {}
        t0 = time.perf_counter()
        rec = self.twin.step(tick, messages)                                  # step 3
        t1 = time.perf_counter()
        lat["twin"] = (t1 - t0) * 1e3
        zn, mn, ze, me = self._normalise(rec)
        self.buf_node.append(np.concatenate([zn, mn], -1))
        self.buf_edge.append(np.concatenate([ze, me], -1))
        self.buf_fresh.append(rec.freshness)
        res = StepResult(tick=tick, status=rec.status or "", freshness=rec.freshness)

        # forecast made τ ticks ago vs the current observation (residual (2.8))
        due = self.pending.pop(tick, None)
        if due is not None:
            tn, tm = torch.from_numpy(zn)[None], torch.from_numpy(mn)[None]
            te, tem = torch.from_numpy(ze)[None], torch.from_numpy(me)[None]
            flags, resids, node_r = [], [], []
            for mem, out in zip(self.members, due):
                r, rn = forecast_residual(out, tn, tm, te, tem, self.cfg.train.lambda_z,
                                          mem.model.cfg.use_twin_state, per_node=True)
                resids.append(float(r[0]))
                flags.append(float(r[0]) > mem.epsilon)
                node_r.append(rn[0].numpy())
            res.residual = float(np.mean(resids))
            self.last_anomaly = bool(np.mean(flags) >= 0.5)
            self.last_node_residual = np.mean(node_r, 0)
            self.last_victim = locate_victim(self.last_node_residual, self.topology.node_names, self.node_normal_scale)
        res.anomaly = self.last_anomaly
        if len(self.buf_node) < self.T:
            res.status = "warming_up"
            res.latency_ms = lat
            return res

        t2 = time.perf_counter()
        node = torch.from_numpy(np.stack(self.buf_node))[None]                # step 4
        edge = torch.from_numpy(np.stack(self.buf_edge))[None]
        fresh = torch.tensor(list(self.buf_fresh), dtype=torch.float32)[None]
        member_probs, outs = [], []
        for mem in self.members:                                               # steps 5-6
            out = mem.model(node, edge, fresh, self.edge_index)
            member_probs.append(softmax(out["logits"].numpy(), mem.temperature)[0])
            outs.append(dict(node_pred=out["node_pred"], edge_pred=out["edge_pred"]))
        self.pending[tick + self.tau] = outs
        t3 = time.perf_counter()
        lat["model"] = (t3 - t2) * 1e3
        probs = np.mean(member_probs, 0)
        u = ensemble_uncertainty(member_probs)                                  # step 7
        a = self.risk.assess(probs, u, rec.freshness, self.last_victim, res.anomaly, tick=tick)  # step 8
        res.probs, res.u, res.assessment = probs, u, a
        t4 = time.perf_counter()
        lat["risk"] = (t4 - t3) * 1e3
        t_now = now if now is not None else (tick + 1) * self.cfg.telemetry.tick_ms / 1000
        if self.responder is not None and hasattr(self.responder, "observe"):
            self.responder.observe(a.R_low, t_now)           # σ_R and hysteresis (2.18) see every tick, on the
                                                             # risk an automatic action follows (R⁻)
        if a.level == 0 and not res.anomaly and hasattr(self.context_builder, "update_baseline"):
            self.context_builder.update_baseline(tick)        # twin's normal profile of aggregates
        if a.level > 0 and not a.blocked and self.responder is not None and self.context_builder is not None:
            ctx = self.context_builder(tick, a)                                  # steps 9-14
            if ctx is not None:
                decision = self.responder(ctx, a.level, t_now)
                res.response = decision
        lat["response"] = (time.perf_counter() - t4) * 1e3
        lat["total"] = (time.perf_counter() - t0) * 1e3
        res.latency_ms = lat
        return res


# --------------------------------------------------------------------- demo
def load_members(cfg: Config, root: Path, n: int, device: str = "cpu") -> List[Member]:
    members = []
    for d in sorted((root / "dtcatgard").glob("seed_*"))[:n]:
        if not (d / "model.pt").exists():
            continue
        rec = json.loads((d / "record.json").read_text())
        m = DTCatGard(cfg.model)
        m.load_state_dict(torch.load(d / "model.pt", map_location=device))
        m.eval()
        members.append(Member(m, rec["temperature"], rec["epsilon"]))
    return members


def node_normal_scale(root: Path) -> Optional[np.ndarray]:
    """Normal level of every node's forecast residual (median over the clean normal windows of the
    validation part of seed 0), for locate_victim. Models trained before 16.10.2026 saved only the test
    residuals; for them the test part is used (an unsupervised statistic, but of the test part)."""
    d = root / "dtcatgard" / "seed_00"
    for res, pred in (("val_node_residual.npy", "val_predictions.csv"), ("test_node_residual.npy", "predictions.csv")):
        if (d / res).exists() and (d / pred).exists():
            m = pd.read_csv(d / pred)["clean_normal"].to_numpy() == 1
            r = np.load(d / res)
            if len(r) == len(m) and m.any():
                return np.median(r[m], axis=0) + 1e-6
    return None


def offer_schedule(messages: Sequence[TelemetryMessage], n_ticks: int, tick_s: float, deadline_ms: float):
    """Messages grouped by the first tick whose decision deadline is after their arrival."""
    import math
    by_tick: List[List[TelemetryMessage]] = [[] for _ in range(n_ticks)]
    for m in messages:
        k = int(math.ceil((m.received_at - deadline_ms / 1000.0) / tick_s - 1.0 - 1e-9))
        k = max(k, m.tick)
        if 0 <= k < n_ticks:
            by_tick[k].append(m)
    return by_tick


def run_online_demo(cfg: Config, run_id: Optional[int] = None, n_ticks: Optional[int] = None,
                    log: Callable[[str], None] = print) -> Dict:
    from ..data.build import make_topology
    from ..data.synthetic import SyntheticSDN
    from .response_adapter import make_responder

    root = Path(cfg.paths.runs_dir) / cfg.data.dataset
    scaler = Scaler.from_dict(json.loads((root / "common" / "scaler.json").read_text()))
    members = load_members(cfg, root, cfg.ensemble.size)
    if not members:
        raise SystemExit("no trained DT-CATGARD models found; run `dtcg train` first")
    topo = make_topology(cfg.data.generator.topology)
    run_id = cfg.data.generator.n_runs - 1 if run_id is None else run_id
    seed = cfg.seed * 1000 + run_id
    tick_s = cfg.telemetry.tick_ms / 1000.0
    sim = SyntheticSDN(topo, cfg.data.generator, tick_s=tick_s)
    run = sim.run(run_id, seed, snapshot_every=5)
    n = min(run.n_ticks, n_ticks or run.n_ticks)
    sched = offer_schedule(run.messages, n, tick_s, cfg.twin.deadline_ms)
    responder, builder = make_responder(cfg, topo, run)
    # per-node normal scale for locating the victim: median node residual on clean normal validation windows
    node_scale = node_normal_scale(root)
    pipe = OnlinePipeline(cfg, topo, scaler, members, node_scale, responder, builder)
    rows = []
    t_start = time.perf_counter()
    for t in range(n):
        r = pipe.step(t, sched[t])
        if t < run.warmup_ticks:
            continue
        a = r.assessment
        resp = r.response or {}
        rows.append(dict(
            tick=t, label=CLASSES[run.labels[t]], status=r.status, freshness=round(r.freshness, 4),
            pred=CLASSES[int(np.argmax(r.probs))] if r.probs is not None else None,
            p_max=None if r.probs is None else round(float(r.probs.max()), 4), u=round(r.u, 4),
            anomaly=int(r.anomaly), victim=None if a is None else a.victim,
            R=None if a is None else round(a.R, 4), R_low=None if a is None else round(a.R_low, 4),
            top_class=None if a is None else a.top_class,
            level=None if a is None else a.level, action=None if a is None else a.action,
            blocked=None if a is None else int(a.blocked),
            response_applied=resp.get("applied"), response_reason=resp.get("reason"),
            response_rules=resp.get("n_rules"), synthesis_ms=resp.get("synthesis_ms"),
            latency_total_ms=round(r.latency_ms.get("total", np.nan), 3),
            latency_model_ms=round(r.latency_ms.get("model", np.nan), 3)))
    df = pd.DataFrame(rows)
    out = root / "online" / f"run_{run_id}"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "decisions.csv", index=False)
    summary = summarise(df, run, tick_s)
    summary.update(run_id=run_id, seed=seed, ticks=int(n), members=len(members),
                   wall_time_s=time.perf_counter() - t_start)
    write_json(str(out / "summary.json"), summary)
    log(f"online run {run_id}: {len(df)} ticks; actions {summary['actions']}; "
        f"episodes detected {summary['episodes_detected']}/{summary['episodes']}; "
        f"median detection delay {summary['median_detection_delay_s']} s; "
        f"false alarms per hour {summary['false_alarm_events_per_hour']}; "
        f"latency mean {summary['latency_total_ms']['mean']:.1f} ms (p95 {summary['latency_total_ms']['p95']:.1f})")
    return summary


def summarise(df: pd.DataFrame, run, tick_s: float) -> Dict:
    det_delays, detected = [], 0
    for ep in run.episodes:
        seg = df[(df.tick >= ep.start) & (df.tick < ep.end)]
        hit = seg[seg["action"].isin(["template", "nsga2", "alert"])]
        if len(hit):
            detected += 1
            det_delays.append((int(hit.tick.iloc[0]) - ep.start) * tick_s)
    normal = df[df.label == "Normal"]
    # false-alarm events: runs of consecutive acting ticks on normal ticks (gaps < 2 s merge)
    ticks = normal[normal["action"].isin(["template", "nsga2", "alert"])].tick.to_numpy()
    events = 0
    if len(ticks):
        events = 1 + int((np.diff(ticks) > int(2.0 / tick_s)).sum())
    hours = len(normal) * tick_s / 3600.0
    lat = df["latency_total_ms"].dropna().to_numpy()
    by_class = {}
    for c in CLASSES:
        seg = df[df.label == c]
        if len(seg):
            by_class[c] = dict(ticks=int(len(seg)), acting_share=float(seg["action"].isin(["template", "nsga2", "alert"]).mean()),
                               pred_accuracy=float((seg["pred"] == c).mean()))
    applied = df["response_applied"].fillna(False).astype(bool)
    return dict(
        actions=df["action"].value_counts(dropna=True).to_dict(),
        blocked_by_freshness=int(df["blocked"].fillna(0).sum()),
        responses_applied=int(applied.sum()),
        episodes=len(run.episodes), episodes_detected=detected,
        median_detection_delay_s=float(np.median(det_delays)) if det_delays else None,
        false_alarm_events=events, false_alarm_events_per_hour=round(events / hours, 2) if hours else None,
        normal_acting_tick_share=float(normal["action"].isin(["template", "nsga2", "alert"]).mean()) if len(normal) else None,
        by_class=by_class,
        latency_total_ms=dict(mean=float(lat.mean()), p95=float(np.percentile(lat, 95))) if len(lat) else None,
        synthesis_ms=dict(mean=float(df["synthesis_ms"].dropna().mean())) if df["synthesis_ms"].notna().any() else None,
    )
