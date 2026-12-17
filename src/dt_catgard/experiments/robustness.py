"""Robustness (table 3.7): missing features and a lagging twin.

Uses the trained DT-CATGARD runs (runs/<dataset>/dtcatgard/seed_XX/model.pt) and
the shared split; nothing is retrained.
  * missing 10 %: in every tick of every test window 10 % of the measured cells
    (node and edge features) are removed -- value 0, mask 0, as the twin does
    for a missing measurement;
  * twin lag 300 ms: the decision at tick t is made on the window that ends at
    t − 3 (the twin is three ticks behind) with Freshness = exp(−0.3/κ); the label
    is the one of tick t. The share of attack windows whose level would call for
    an automatic action but is blocked by the freshness limit is reported.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, List

import numpy as np
import torch

from ..calibration.metrics import classification_metrics, softmax
from ..config import Config
from ..data.windows import iterate_batches
from ..models.detector import DTCatGard
from ..risk import RiskModel
from ..schema import N_EDGE_FEATURES, N_NODE_FEATURES, NORMAL
from ..topology import Topology
from ..training.runner import prepare
from ..training.trainer import resolve_device, to_device
from ..utils.repro import write_json


@torch.no_grad()
def _logits(model, data, ends, device, missing: float = 0.0, lag: int = 0, fresh_value=None, seed: int = 0):
    rng = torch.Generator().manual_seed(seed)
    ei = data.edge_index.to(device)
    out = []
    for b in iterate_batches(data, np.asarray(ends) - lag, 512):
        node, edge, fresh = b["node"], b["edge"], b["fresh"]
        if missing > 0:
            for x, nf in ((node, N_NODE_FEATURES), (edge, N_EDGE_FEATURES)):
                drop = (torch.rand(x.shape[:-1] + (nf,), generator=rng) < missing).float()
                keep = 1.0 - drop
                x[..., :nf] *= keep
                x[..., nf:] *= keep
        if fresh_value is not None:
            fresh = torch.full_like(fresh, fresh_value)
        bb = to_device(dict(node=node, edge=edge, fresh=fresh), device)
        out.append(model(bb["node"], bb["edge"], bb["fresh"], ei)["logits"].cpu().numpy())
    return np.concatenate(out)


def run_robustness(cfg: Config, seeds: List[int], log: Callable[[str], None] = print) -> Dict:
    prep = prepare(cfg, log=log)
    device = resolve_device(cfg.train.device)
    topo = Topology.fig3_1() if cfg.data.generator.topology == "fig3_1" else None
    risk = RiskModel(cfg.risk, cfg.twin, topo) if topo else None
    lag_ticks = int(round(300 / cfg.telemetry.tick_ms))
    fresh_lag = float(np.exp(-0.3 / cfg.twin.kappa_s))
    rows = []
    ends = prep.split.test
    ends_lag = ends[np.isin(ends - lag_ticks, ends)]   # lagged window is also a valid test window of the same run
    y = prep.ds.labels[ends]
    y_lag = prep.ds.labels[ends_lag]
    for seed in seeds:
        rdir = prep.root / "dtcatgard" / f"seed_{seed:02d}"
        if not (rdir / "model.pt").exists():
            log(f"no trained model for seed {seed} ({rdir}); run `dtcg train` first")
            continue
        import json
        rec = json.loads((rdir / "record.json").read_text())
        model = DTCatGard(cfg.model).to(device)
        model.load_state_dict(torch.load(rdir / "model.pt", map_location=device))
        model.eval()
        t_c = rec["temperature"]
        base = classification_metrics(y, softmax(_logits(model, prep.data, ends, device), t_c))
        miss = classification_metrics(y, softmax(_logits(model, prep.data, ends, device, missing=0.10, seed=seed), t_c))
        p_lag = softmax(_logits(model, prep.data, ends_lag, device, lag=lag_ticks, fresh_value=fresh_lag), t_c)
        lag = classification_metrics(y_lag, p_lag)
        blocked = None
        if risk is not None:
            # risk without the freshness factor decides whether an action would be wanted
            want, blk = 0, 0
            for p, yy in zip(p_lag, y_lag):
                if yy == NORMAL:
                    continue
                a_fresh = risk.assess(p, 0.0, 1.0, None, False)
                a_lag = risk.assess(p, 0.0, fresh_lag, None, False)
                if a_fresh.level > 0:
                    want += 1
                    blk += int(a_lag.blocked or a_lag.level == 0)
            blocked = blk / want if want else None
        row = dict(seed=seed, baseline_macro_f1=base["macro_f1"], missing10_macro_f1=miss["macro_f1"],
                   lag300_macro_f1=lag["macro_f1"], lag300_freshness=fresh_lag,
                   lag300_automation_blocked_share=blocked)
        rows.append(row)
        log(f"seed {seed}: macro-F1 {base['macro_f1']:.4f}; 10 % missing {miss['macro_f1']:.4f}; "
            f"lag 300 ms {lag['macro_f1']:.4f} (freshness {fresh_lag:.2f}, automation blocked "
            f"{'n/a' if blocked is None else f'{100 * blocked:.0f} %'})")
    out = Path(cfg.paths.results_dir) / cfg.data.dataset / "robustness.json"
    write_json(str(out), dict(rows=rows, lag_ticks=lag_ticks, missing_share=0.10))
    log(f"saved {out}")
    return dict(rows=rows)
