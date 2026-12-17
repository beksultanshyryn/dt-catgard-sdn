"""Benchmark of the response methods (table 3.5, figs. 3.10-3.11).

`run_benchmark(contexts, cfg, seeds)` runs greedy, differential evolution and
NSGA-II with the knee rule (2.17) on every context and seed, scores the selected
policies with the simulation ground truth (`evaluate_ground_truth`) and returns

  * a pandas DataFrame with one row per (context, seed, method): method,
    residual_risk_pct, added_latency_ms, tcam_pct, legit_gbps, synthesis_ms,
    feasible (+ context_id, attack_class, seed, n_candidates, n_rules);
  * a list of NSGA-II logs (one per context and seed) with keys hv_history,
    pareto, knee, attack_class, context_id (+ seed, population, normalisation
    bounds), from which figs. 3.10 and 3.11 are drawn (`save_logs` → JSON).

synthesis_ms is the wall-clock time of candidate evaluation and search measured
with time.perf_counter (candidate generation and the evaluator's precomputation
included). `feasible` says whether the selected policy satisfies all
constraints of (2.16) in the twin. The baselines' policies are scored as they
are, feasible or not (greedy ignores ρ by design); NSGA-II without a feasible
policy takes no action (Algorithm 1, line 14) and is scored as the empty policy.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ..config import ResponseCfg
from .baselines import differential_evolution, greedy
from .candidates import generate_candidates
from .context import ResponseContext
from .evaluator import PolicyEvaluator, evaluate_ground_truth, policy_rules
from .nsga2 import run_nsga2, summarize

METHODS = ("greedy", "de", "nsga2_knee")
COLUMNS = ["context_id", "attack_class", "seed", "method", "residual_risk_pct", "added_latency_ms", "tcam_pct",
           "legit_gbps", "synthesis_ms", "feasible", "n_candidates", "n_rules"]


def run_benchmark(contexts: Sequence[ResponseContext], cfg: ResponseCfg, seeds: Sequence[int] = (0,),
                  context_ids: Optional[Sequence[str]] = None) -> Tuple[pd.DataFrame, List[Dict[str, Any]]]:
    rows: List[Dict[str, Any]] = []
    logs: List[Dict[str, Any]] = []
    ids = list(context_ids) if context_ids is not None else [f"ctx{i}" for i in range(len(contexts))]
    for cid, ctx in zip(ids, contexts):
        for seed in seeds:
            for method in METHODS:
                t0 = time.perf_counter()
                cands = generate_candidates(ctx)
                ev = PolicyEvaluator(ctx, cands, cfg, seed=seed)
                if method == "greedy":
                    res = greedy(ev, cfg)
                    bits, feasible = res.bits, res.feasible
                elif method == "de":
                    res = differential_evolution(ev, cfg, seed=seed)
                    bits, feasible = res.bits, res.feasible
                else:
                    res = run_nsga2(ev, cfg, seed=seed)
                    feasible = res.knee is not None
                    bits = ev.active_mask(res.X[res.knee]) if feasible else np.zeros(ev.m, dtype=bool)
                ms = 1000.0 * (time.perf_counter() - t0)
                if method == "nsga2_knee":
                    log = summarize(res)
                    log.update(attack_class=ctx.attack_class, context_id=cid, seed=int(seed), synthesis_ms=ms)
                    logs.append(log)
                rules = policy_rules(bits, cands)
                gt = evaluate_ground_truth(rules, ctx, cfg, synthesis_ms=ms)
                rows.append(dict(context_id=cid, attack_class=ctx.attack_class, seed=int(seed), method=method,
                                 feasible=bool(feasible), n_candidates=len(cands), n_rules=len(rules), **gt))
    return pd.DataFrame(rows, columns=COLUMNS), logs


def summary_table(df: pd.DataFrame) -> pd.DataFrame:
    """Mean ± std per method (layout of table 3.5)."""
    cols = ["residual_risk_pct", "added_latency_ms", "tcam_pct", "legit_gbps", "synthesis_ms"]
    agg = df.groupby("method")[cols].agg(["mean", "std"])
    agg["feasible_share"] = df.groupby("method")["feasible"].mean()
    return agg.reindex([m for m in METHODS if m in agg.index])


def save_logs(logs: Sequence[Dict[str, Any]], path: str) -> None:
    """Write NSGA-II logs to JSON (figures are drawn from this file later)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(list(logs), fh, ensure_ascii=False, indent=1, default=_json_default)


def load_logs(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    raise TypeError(f"not JSON serialisable: {type(obj)}")
