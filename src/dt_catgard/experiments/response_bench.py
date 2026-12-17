"""Response benchmark (table 3.5, figs. 3.10-3.11): greedy method, differential
evolution and NSGA-II with the knee point, on the same contexts.

Contexts are taken from the synthetic runs (traffic snapshots saved by the
generator) inside attack episodes, after the ramp-up, plus the scenario
contexts of the response module. For each context:
  * per-aggregate suspicion is estimated label-free by the twin rule of
    pipeline/response_adapter.py; its baseline is learned on snapshots of the same
    run that precede the context and lie outside attack episodes (labels are used
    only to pick those snapshots);
  * ASSUMPTION: risk of the true class R = 0.55 (the level-2 band where NSGA-II is
    used), 0.02 for the other classes -- the benchmark compares optimisers on a
    given threat, not the detector;
  * every method is scored with the simulation ground truth (evaluate_ground_truth).
NSGA-II logs (hypervolume per generation, final feasible Pareto set, knee) are
saved so that figures are drawn from them.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Dict, List

import numpy as np

from ..calibration.metrics import bootstrap_ci
from ..config import Config
from ..data.build import dataset_dir, load_side, make_topology
from ..pipeline.response_adapter import AggregateBaseline, snapshot_context
from ..schema import CLASSES
from ..utils.repro import environment, write_json


def contexts_from_runs(cfg: Config, per_class: int = 6, seed: int = 0) -> List:
    topo = make_topology(cfg.data.generator.topology)
    side = load_side(dataset_dir(cfg))
    rng = np.random.default_rng(seed)
    pools: Dict[str, list] = {c: [] for c in CLASSES[1:]}
    for run in side:
        snaps = {int(k): v for k, v in run["snapshots"].items()}
        keys = sorted(snaps)
        episodes = run["episodes"]

        def in_attack(t, eps=episodes):   # bind this run's episodes (not the loop variable)
            return any(e["start"] <= t < e["end"] for e in eps)

        for ep in episodes:
            ramp_ticks = int(ep["params"].get("ramp", 3.0) / (cfg.telemetry.tick_ms / 1000.0))
            cand = [t for t in keys if ep["start"] + ramp_ticks <= t < ep["end"]]
            if cand:
                pools[ep["cls"]].append((run["run_id"], int(rng.choice(cand)), snaps, keys, in_attack))
    contexts = []
    for cls, items in pools.items():
        if not items:
            continue
        pick = rng.choice(len(items), size=min(per_class, len(items)), replace=False)
        for i in pick:
            run_id, t, snaps, keys, in_attack = items[int(i)]
            base = AggregateBaseline(alpha=0.05)
            for k in keys:
                if k >= t:
                    break
                if not in_attack(k):
                    base.update(snaps[k]["aggregates"])
            risks = {c: (0.55 if c == cls else 0.02) for c in CLASSES[1:]}
            a = SimpleNamespace(risks=risks, top_class=cls, victim=None)
            ctx = snapshot_context(snaps[t], topo, cfg, a, base)
            ctx.meta.update(source="synthetic_run", run_id=run_id, tick=t, true_class=cls)
            contexts.append(ctx)
    return contexts


def run_response_benchmark(cfg: Config, seeds: List[int], log: Callable[[str], None] = print,
                           per_class: int = 6) -> Dict:
    from ..response import benchmark as bm

    contexts = contexts_from_runs(cfg, per_class=per_class)
    source = "snapshots of the synthetic runs"
    if not contexts:
        from ..response.scenarios import make_context
        topo = make_topology(cfg.data.generator.topology)
        rng = np.random.default_rng(0)
        contexts = [make_context(topo, c, rng) for c in CLASSES[1:] for _ in range(per_class)]
        source = "scenario contexts of the response module"
    log(f"response benchmark: {len(contexts)} contexts ({source}), seeds {seeds}")
    ids = [f"run{c.meta.get('run_id', '-')}_t{c.meta.get('tick', i)}_{c.meta.get('true_class', c.attack_class)}"
           for i, c in enumerate(contexts)]
    df, logs = bm.run_benchmark(contexts, cfg.response, seeds=seeds, context_ids=ids)
    res = Path(cfg.paths.results_dir) / cfg.data.dataset
    res.mkdir(parents=True, exist_ok=True)
    df.to_csv(res / "response_benchmark.csv", index=False)
    summary = {}
    for method, g in df.groupby("method", sort=False):
        def cell(col, scale=1.0, digits=2):
            ci = bootstrap_ci((g[col].astype(float) * scale).tolist(), n_boot=2000)
            return f"{ci['mean']:.{digits}f} [{ci['lo']:.{digits}f}; {ci['hi']:.{digits}f}]"
        summary[method] = dict(residual_risk_pct=cell("residual_risk_pct"), added_latency_ms=cell("added_latency_ms"),
                               tcam_pct=cell("tcam_pct"), legit_mbps=cell("legit_gbps", 1000.0, 1),
                               synthesis_ms=cell("synthesis_ms", 1.0, 1),
                               feasible_pct=f"{100.0 * g['feasible'].astype(float).mean():.1f}", n=int(len(g)))
        log(f"  {method:10s} residual risk {summary[method]['residual_risk_pct']} %, +latency "
            f"{summary[method]['added_latency_ms']} ms, TCAM {summary[method]['tcam_pct']} %, legit "
            f"{summary[method]['legit_mbps']} Mbit/s, synthesis {summary[method]['synthesis_ms']} ms")
    write_json(str(res / "response_benchmark.json"), dict(summary=summary, n_contexts=len(contexts), source=source,
                                                         seeds=seeds, environment=environment(),
                                                         contexts=[c.meta for c in contexts]))
    # compact logs for the figures (kept in git); full logs with population histories under runs/
    keep = ("context_id", "attack_class", "seed", "hv_history", "pareto", "knee")
    write_json(str(res / "response_logs.json"), [{k: l.get(k) for k in keep} for l in logs])
    full = Path(cfg.paths.runs_dir) / cfg.data.dataset / "response" / "response_logs_full.json"
    write_json(str(full), logs)
    log(f"saved {res / 'response_benchmark.json'}")
    return summary
