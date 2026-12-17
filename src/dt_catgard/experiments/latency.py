"""Latency by topology scale (table 3.4).

For each scale of table 2.4 (10/25/50/100 switches with 50/150/300/600 hosts)
the time of one decision step on this machine is measured in-process:
  twin       validation + update (2.2) + freshness (2.3) of one telemetry message
  window     normalisation and assembly of W_t
  model      encoder + both heads for one window (batch of 1)
  risk       (2.12)-(2.13) and the level decision
The network part of the path (collector -> twin -> controller) is not included;
on the testbed it has to be measured from the timestamps of the run records.
Model weights are untrained here: latency does not depend on their values.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Callable, Dict, List

import numpy as np
import torch

from ..config import Config
from ..models.detector import DTCatGard
from ..risk import RiskModel
from ..schema import N_EDGE_FEATURES, N_NODE_FEATURES
from ..telemetry import TelemetryMessage
from ..topology import SCALES, Topology
from ..training.trainer import resolve_device
from ..twin import DigitalTwin
from ..utils.repro import environment, write_json


def _stats(xs: List[float]) -> Dict:
    a = np.asarray(xs)
    return dict(mean_ms=float(a.mean()), p95_ms=float(np.percentile(a, 95)), n=int(len(a)))


@torch.no_grad()
def measure_scale(cfg: Config, topo: Topology, reps: int = 50, warmup: int = 5, device: str = "cpu") -> Dict:
    T = cfg.telemetry.window
    n, e = topo.n_nodes, topo.n_edges
    rng = np.random.default_rng(0)
    dev = torch.device(device)
    model = DTCatGard(cfg.model).to(dev).eval()
    edge_index = torch.from_numpy(topo.edge_index()).to(dev)
    twin = DigitalTwin(topo, cfg.twin, tick_s=cfg.telemetry.tick_ms / 1000.0)
    risk = RiskModel(cfg.risk, cfg.twin, topo)
    mu_n, sd_n = np.zeros(N_NODE_FEATURES, np.float32), np.ones(N_NODE_FEATURES, np.float32)
    mu_e, sd_e = np.zeros(N_EDGE_FEATURES, np.float32), np.ones(N_EDGE_FEATURES, np.float32)
    buf_n, buf_e = [], []
    t_twin, t_win, t_model, t_risk, t_total = [], [], [], [], []
    for k in range(T + reps + warmup):
        msg = TelemetryMessage(seq=k, tick=k, timestamp=(k + 1) * 0.1, received_at=(k + 1) * 0.1 + 0.002,
                               node_values=rng.random((n, N_NODE_FEATURES)).astype(np.float32),
                               edge_values=rng.random((e, N_EDGE_FEATURES)).astype(np.float32))
        t0 = time.perf_counter()
        rec = twin.step(k, [msg])
        t1 = time.perf_counter()
        zn = np.where(rec.node_mask, (rec.node_x - mu_n) / sd_n, 0.0).astype(np.float32)
        ze = np.where(rec.edge_mask, (rec.edge_x - mu_e) / sd_e, 0.0).astype(np.float32)
        buf_n.append(np.concatenate([zn, rec.node_mask.astype(np.float32)], -1))
        buf_e.append(np.concatenate([ze, rec.edge_mask.astype(np.float32)], -1))
        if len(buf_n) < T:
            continue
        buf_n, buf_e = buf_n[-T:], buf_e[-T:]
        node = torch.from_numpy(np.stack(buf_n))[None].to(dev)
        edge = torch.from_numpy(np.stack(buf_e))[None].to(dev)
        fresh = torch.full((1, T), rec.freshness).to(dev)
        t2 = time.perf_counter()
        out = model(node, edge, fresh, edge_index)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        p = torch.softmax(out["logits"][0], -1).cpu().numpy()
        t3 = time.perf_counter()
        risk.assess(p, 0.0, rec.freshness, None, False, tick=k)
        t4 = time.perf_counter()
        if k >= T + warmup:
            t_twin.append((t1 - t0) * 1e3)
            t_win.append((t2 - t1) * 1e3)
            t_model.append((t3 - t2) * 1e3)
            t_risk.append((t4 - t3) * 1e3)
            t_total.append((t4 - t0) * 1e3)
    return dict(topology=topo.name, n_switches=len(topo.switches), n_hosts=len(topo.hosts), N=n, E=e,
                twin=_stats(t_twin), window=_stats(t_win), model=_stats(t_model), risk=_stats(t_risk),
                total=_stats(t_total))


def run_latency(cfg: Config, log: Callable[[str], None] = print, reps: int = 50) -> List[Dict]:
    device = str(resolve_device(cfg.train.device))
    rows = []
    for s, h in SCALES:
        topo = Topology.scaled(s, h)
        r = measure_scale(cfg, topo, reps=reps, device=device)
        rows.append(r)
        log(f"{s:3d} switches / {h:3d} hosts (N={r['N']}, E={r['E']}): total {r['total']['mean_ms']:.1f} ms "
            f"(p95 {r['total']['p95_ms']:.1f}); model {r['model']['mean_ms']:.1f} ms, twin {r['twin']['mean_ms']:.2f} ms")
    out = Path(cfg.paths.results_dir) / cfg.data.dataset / "latency.json"
    write_json(str(out), dict(rows=rows, device=device, environment=environment(),
                              note="in-process time of one decision step; network path not included"))
    log(f"saved {out}")
    return rows
