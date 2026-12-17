"""Ablation (table 3.3): contribution of attention, twin state, graph and calibration.

Ladder (ASSUMPTION: the order of the steps is not spelled out in the text):
  A  temporal model on traffic features only (no twin state, no graph, no attention)
  B  A + twin state (Z features, masks, freshness)
  C  B + graph context (message passing over the topology)
  D  C + attention (graph attention with edge features and attention over ticks) = full model
  E  D + temperature calibration (full model with T_c)
All steps use the same windows, split, seeds, loss and selection rule. A-C are
trained here; D/E reuse the DT-CATGARD runs if they exist.
Calibration does not change the argmax, so its effect is reported on ECE and on
the decision by a probability threshold at validation FPR <= 1 %.
"""
from __future__ import annotations

from typing import Callable, List

from ..config import Config
from ..training.runner import prepare, run_seed

LADDER = [
    ("A_traffic_temporal", {"model.use_twin_state": False, "model.use_graph": False, "model.use_attention": False}),
    ("B_plus_twin", {"model.use_twin_state": True, "model.use_graph": False, "model.use_attention": False}),
    ("C_plus_graph", {"model.use_twin_state": True, "model.use_graph": True, "model.use_attention": False}),
]
# Ablation by removal: one component taken out of the full model at a time (the reviewers' question:
# what does the twin add when the graph is there, and the other way round), and the forecast of the
# twin state (lambda_z = 0 in (2.8): the forecasting branch predicts the traffic features only).
REMOVAL = [
    ("R_no_twin", {"model.use_twin_state": False}),
    ("R_no_graph", {"model.use_graph": False}),
    ("R_no_twin_no_graph", {"model.use_twin_state": False, "model.use_graph": False}),
    ("R_no_state_forecast", {"train.lambda_z": 0.0}),
]


def run_ablation(cfg: Config, seeds: List[int], log: Callable[[str], None] = print, variants=None) -> None:
    prep = prepare(cfg, log=log)
    for seed in seeds:
        for name, overrides in (LADDER if variants is None else variants):
            out = prep.root / f"ablation_{name}" / f"seed_{seed:02d}" / "metrics.json"
            if out.exists():
                log(f"skip {name} seed {seed}: {out} exists")
                continue
            run_seed(prep, seed, model_name=f"ablation_{name}", cfg=cfg.replace(**overrides), log=log,
                     save_model=cfg.train.save_models)   # article protocol: frozen before the fresh test
        full = prep.root / "dtcatgard" / f"seed_{seed:02d}" / "metrics.json"
        if cfg.train.save_models:          # article protocol: the full model is trained by its own job
            continue
        if not full.exists():
            log(f"full model for seed {seed} not found -- training it (steps D/E)")
            run_seed(prep, seed, log=log)
