"""Building tick data sets: synthetic runs -> digital twin -> TickDataset.

The same twin code processes messages of the synthetic generator and of the
testbed collector, so the data set format does not depend on the source.
"""
from __future__ import annotations

import gzip
import json
import time
from pathlib import Path
from typing import Callable, List, Optional

import numpy as np

from ..config import Config
from ..topology import Topology
from ..twin import run_twin
from .store import TickDataset, _json_default
from .synthetic import SyntheticSDN


def make_topology(name: str) -> Topology:
    if name == "fig3_1":
        return Topology.fig3_1()
    if name.startswith("scaled_"):
        s, h = name[len("scaled_"):].split("x")
        return Topology.scaled(int(s), int(h))
    raise ValueError(f"unknown topology {name}")


def build_synthetic(cfg: Config, out_dir: Optional[str] = None,
                    log: Callable[[str], None] = print) -> TickDataset:
    """Generate cfg.data.generator.n_runs runs, pass them through the twin, drop warm-ups.

    Run r uses seed cfg.seed * 1000 + r. Side products (episodes, operational
    events, traffic snapshots for response experiments, twin statistics) are
    written next to the data set.
    """
    g = cfg.data.generator
    topo = make_topology(g.topology)
    tick_s = cfg.telemetry.tick_ms / 1000.0
    sim = SyntheticSDN(topo, g, tick_s=tick_s)
    parts: List[TickDataset] = []
    side = []
    for r in range(g.n_runs):
        t0 = time.perf_counter()
        seed = cfg.seed * 1000 + r
        run = sim.run(r, seed)
        records = run_twin(topo, cfg.twin, run.messages, run.n_ticks, tick_s=tick_s)
        n_quar = sum(1 for rec in records if rec.quarantined)
        n_missing = sum(1 for rec in records if not rec.accepted)
        part = TickDataset.from_records(
            records, run.labels, run_id=r, edge_index=topo.edge_index(), start=run.warmup_ticks,
            meta=dict(run_id=r, seed=seed, warmup_ticks=run.warmup_ticks, n_ticks=run.n_ticks))
        parts.append(part)
        side.append(dict(run_id=r, seed=seed, warmup_ticks=run.warmup_ticks,
                         episodes=[dict(cls=e.cls, start=e.start, end=e.end, params=e.params) for e in run.episodes],
                         events=run.events, snapshots=run.snapshots,
                         twin=dict(quarantined_ticks=n_quar, missing_ticks=n_missing,
                                   messages=len(run.messages))))
        log(f"run {r}: {run.n_ticks} ticks ({run.warmup_ticks} warm-up), {len(run.episodes)} attack episodes, "
            f"{len(run.events)} operational events, missing {n_missing}, quarantined {n_quar} "
            f"[{time.perf_counter() - t0:.1f} s]")
    ds = TickDataset.concat(parts)
    ds.meta.update(source="synthetic", topology=g.topology, node_names=topo.node_names,
                   roles=[r.value for r in topo.roles], edge_types=[t.value for t in topo.edge_types],
                   generator=cfg.to_dict()["data"]["generator"], twin=cfg.to_dict()["twin"],
                   tick_ms=cfg.telemetry.tick_ms, base_seed=cfg.seed)
    if out_dir:
        ds.save(out_dir)
        with gzip.open(Path(out_dir) / "runs.json.gz", "wt", encoding="utf-8") as fh:
            json.dump(side, fh, default=_json_default)
        log(f"saved {ds.n_ticks} ticks to {out_dir}: {ds.class_counts()}")
    return ds


def load_side(out_dir: str) -> list:
    with gzip.open(Path(out_dir) / "runs.json.gz", "rt", encoding="utf-8") as fh:
        return json.load(fh)


def dataset_dir(cfg: Config) -> str:
    return str(Path(cfg.paths.data_dir) / cfg.data.dataset)


def load_or_build(cfg: Config, log: Callable[[str], None] = print) -> TickDataset:
    d = dataset_dir(cfg)
    if (Path(d) / "ticks.npz").exists():
        return TickDataset.load(d)
    if cfg.data.source != "synthetic":
        raise SystemExit(f"data set {d} not found: build it from the testbed runs first, e.g. "
                         f"dtcg build-dataset --runs-dir runs/stand/main --topology fig3_1 --out {d}")
    return build_synthetic(cfg, out_dir=d, log=log)


def runs_label_check(ds: TickDataset) -> dict:
    """Simple integrity report: class counts per run and overall."""
    out = {}
    for r in np.unique(ds.run_id):
        m = ds.run_id == r
        out[int(r)] = np.bincount(ds.labels[m], minlength=5).tolist()
    return out
