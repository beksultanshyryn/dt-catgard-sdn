"""Configuration search and final training of the baselines (article protocol, section 4; docs/article_log.md,
31.10.2026, before the search): 20 configurations per baseline and input -- the first is the dissertation's
configuration, the other 19 drawn without replacement from a fixed grid (numpy seed 2026) -- each trained on seed 0
(the deep and graph baselines with 10 epochs), selected on the validation part by the rule of DT-CATGARD (macro-F1
of the argmax at FPR <= 1 %; if no configuration meets the FPR limit, the lowest FPR). The selected configuration is
then trained as in the dissertation (30 epochs) on the given seeds. Every point of the search is kept in
runs/<runs_dir>/<data set>/search/<model>_<inputs>/summary.json.

    python -m dt_catgard.article.search --model cnn_lstm --inputs full --phase search
    python -m dt_catgard.article.search --model cnn_lstm --inputs full --phase final --seeds 0 1 2 3 4

The search can run in parallel parts (--configs with disjoint index lists, docs/article_log.md, 01.11); a part trains
only its configurations and leaves the summary to a plain search call after all parts, which trains nothing.

Models: random_forest, hgb, rule (twin signals only, --inputs ignored), cnn1d, lstm, cnn_lstm, attention_lstm,
egraphsage. Base settings (always): configs/stand_offline.yaml, data.dataset=stand_v2_fig3_1, paths.runs_dir=runs/article,
paths.results_dir=results/article, train.save_models=true.
"""
from __future__ import annotations

import argparse
import dataclasses
import itertools
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import f1_score

from ..config import load_config
from ..schema import N_CLASSES, NORMAL
from ..training.baselines import run_deep_baseline
from ..training.runner import prepare
from .baselines import run_ae, run_graph_baseline, run_hgb, run_rf, run_rule

GRID_SEED = 2026
N_CONFIGS = 20
SEARCH_EPOCHS = 10
DEEP = ("cnn1d", "lstm", "cnn_lstm", "attention_lstm")
WIDTH_KEYS = {"cnn1d": ("ch",), "lstm": ("hidden",), "cnn_lstm": ("ch", "hidden"), "attention_lstm": ("hidden", "attn")}


def _sample(grid: Dict[str, list], default: Dict) -> List[Dict]:
    keys = list(grid)
    points = [dict(zip(keys, v)) for v in itertools.product(*(grid[k] for k in keys))]
    others = [p for p in points if p != default]
    rng = np.random.default_rng(GRID_SEED)
    pick = rng.choice(len(others), size=min(N_CONFIGS - 1, len(others)), replace=False)
    return [default] + [others[i] for i in sorted(pick)]


def space(model: str) -> List[Dict]:
    if model in DEEP:
        grid = dict(width=[64, 128, 256], dropout=[0.0, 0.1, 0.3], lr=[3e-4, 1e-3, 3e-3],
                    weight_decay=[1e-5, 1e-4, 1e-3], batch_size=[64, 128, 256])
        return _sample(grid, dict(width=128, dropout=0.1, lr=1e-3, weight_decay=1e-4, batch_size=128))
    if model == "egraphsage":
        grid = dict(hidden=[32, 64, 128], layers=[1, 2, 3], dropout=[0.0, 0.1, 0.3], lr=[3e-4, 1e-3, 3e-3],
                    weight_decay=[1e-5, 1e-4, 1e-3], batch_size=[64, 128, 256])
        return _sample(grid, dict(hidden=64, layers=2, dropout=0.1, lr=1e-3, weight_decay=1e-4, batch_size=128))
    if model == "stgcn":
        grid = dict(channels=[32, 64], blocks=[1, 2], kt=[2, 3], ks=[2, 3], dropout=[0.0, 0.1, 0.3],
                    lr=[3e-4, 1e-3, 3e-3], weight_decay=[1e-5, 1e-4], batch_size=[64, 128])
        return _sample(grid, dict(channels=64, blocks=2, kt=3, ks=3, dropout=0.1, lr=1e-3, weight_decay=1e-4,
                                  batch_size=128))
    if model == "random_forest":
        grid = dict(n_estimators=[100, 200, 400], min_samples_leaf=[1, 2, 5], max_features=["sqrt", 0.1, 0.3],
                    max_depth=[None, 20, 40])
        return _sample(grid, dict(n_estimators=200, min_samples_leaf=2, max_features="sqrt", max_depth=None))
    if model == "hgb":
        grid = dict(learning_rate=[0.03, 0.1, 0.3], max_leaf_nodes=[15, 31, 63], l2_regularization=[0.0, 1.0, 10.0],
                    max_iter=[100, 200, 400], min_samples_leaf=[20, 100])
        return _sample(grid, dict(learning_rate=0.1, max_leaf_nodes=31, l2_regularization=0.0, max_iter=100,
                                  min_samples_leaf=20))
    if model == "ae":          # fixed configuration, no search (docs/article_log.md)
        return [dict(hidden=512, code=64, lr=1e-3, epochs=20, batch_size=512)]
    if model == "rule":
        grid = dict(max_depth=[2, 3, 4], min_samples_leaf=[50, 200, 1000], criterion=["gini", "entropy"])
        return _sample(grid, dict(max_depth=3, min_samples_leaf=200, criterion="gini"))
    raise SystemExit(f"unknown model {model}")


def out_name(model: str, inputs: str, default: bool = False) -> str:
    """<model>_twin / <model>_flow for the searched configuration, + _default for configuration 0 without search
    (docs/article_log.md, 31.10 19:05: the traffic-only defaults and the searched traffic-only variant of the best
    baseline must not share a directory -- the final phase skips seeds already trained)."""
    if model == "rule":
        return "rule_twin"
    if model == "ae":
        return "ae_twin"
    return model + ("_twin" if inputs == "full" else "_flow") + ("_default" if default else "")


def train_one(prep, model: str, conf: Dict, seed: int, name: str, epochs: int, log=print) -> Dict:
    c = dict(conf)
    sets = {"train.epochs": epochs}
    for k in ("lr", "weight_decay", "batch_size"):
        if k in c:
            sets[f"train.{k}"] = c.pop(k)
    p = dataclasses.replace(prep, cfg=prep.cfg.replace(**sets))
    if model in DEEP:
        w = c.pop("width")
        arch = {k: w for k in WIDTH_KEYS[model]} | c
        return run_deep_baseline(p, model, seed, log=log, arch=arch, out_name=name)
    if model == "egraphsage":
        return run_graph_baseline(p, seed, c, name, log=log)
    if model == "stgcn":
        return run_graph_baseline(p, seed, dict(c, arch="stgcn"), name, log=log)
    if model == "random_forest":
        return run_rf(p, seed, c, name, log=log)
    if model == "hgb":
        return run_hgb(p, seed, c, name, log=log)
    if model == "rule":
        return run_rule(p, seed, c, name, log=log)
    if model == "ae":
        return run_ae(prep, seed, conf, name, log=log)
    raise SystemExit(model)


def val_key(run_dir: Path, fpr_limit: float):
    v = pd.read_csv(run_dir / "val_predictions.csv")
    y, pred = v["y_true"].to_numpy(), v["y_pred"].to_numpy()
    f1 = float(f1_score(y, pred, average="macro", labels=list(range(N_CLASSES)), zero_division=0))
    normal = y == NORMAL
    fpr = float((pred[normal] != NORMAL).mean()) if normal.any() else float("nan")
    ok = bool(fpr <= fpr_limit)
    return dict(val_macro_f1=f1, val_fpr=fpr, meets_fpr=ok, key=[int(ok), f1 if ok else -fpr])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--inputs", default="full", choices=("full", "flow"))
    ap.add_argument("--phase", required=True, choices=("search", "final"))
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2, 3, 4])
    ap.add_argument("--config", default="configs/stand_offline.yaml")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--use-default", action="store_true",
                    help="final phase with configuration 0 (the dissertation's), no search (traffic-only variants)")
    ap.add_argument("--configs", type=int, nargs="*", default=None,
                    help="search phase: train only these configuration indices (one parallel part); no summary")
    a = ap.parse_args()
    over = {"data.dataset": "stand_v2_fig3_1", "paths.runs_dir": "runs/article", "paths.results_dir": "results/article",
            "train.save_models": True, "train.baseline_inputs": a.inputs}
    for kv in a.set:
        k, v = kv.split("=", 1)
        over[k] = yaml.safe_load(v)
    cfg = load_config(a.config, over)
    prep = prepare(cfg)
    configs = space(a.model)
    sdir = prep.root / "search" / f"{a.model}_{a.inputs}"
    sdir.mkdir(parents=True, exist_ok=True)
    if a.phase == "search":
        rows = []
        for i, conf in enumerate(configs):
            name = f"search/{a.model}_{a.inputs}/c{i:02d}"
            rd = prep.root / name / "seed_00"
            if a.configs is not None:
                if i in a.configs and not (rd / "metrics.json").exists():
                    epochs = SEARCH_EPOCHS if (a.model in DEEP or a.model in ("egraphsage", "stgcn")) else cfg.train.epochs
                    train_one(prep, a.model, conf, 0, name, epochs)
                continue
            if not (rd / "metrics.json").exists():
                epochs = SEARCH_EPOCHS if (a.model in DEEP or a.model in ("egraphsage", "stgcn")) else cfg.train.epochs
                train_one(prep, a.model, conf, 0, name, epochs)
            rows.append(dict(index=i, config=conf) | val_key(rd, cfg.train.fpr_limit))
        if a.configs is not None:
            print(f"{a.model} {a.inputs}: part {a.configs} done")
            return
        best = max(rows, key=lambda r: tuple(r["key"]))
        for r in rows:
            r["selected"] = r["index"] == best["index"]
        (sdir / "summary.json").write_text(json.dumps(dict(model=a.model, inputs=a.inputs, grid_seed=GRID_SEED,
                                                           search_epochs=SEARCH_EPOCHS, rows=rows), indent=1))
        print(f"{a.model} {a.inputs}: selected c{best['index']:02d} {best['config']} "
              f"val macro-F1 {best['val_macro_f1']:.4f} FPR {best['val_fpr']:.4f}")
    else:
        if a.use_default:
            conf = configs[0]
        else:
            summ = json.loads((sdir / "summary.json").read_text())
            conf = next(r["config"] for r in summ["rows"] if r["selected"])
        for s in a.seeds:
            name = out_name(a.model, a.inputs, a.use_default)
            rd = prep.root / name / f"seed_{s:02d}"
            if (rd / "metrics.json").exists():
                print(f"skip {rd}")
                continue
            train_one(prep, a.model, conf, s, name, cfg.train.epochs)


if __name__ == "__main__":
    main()
