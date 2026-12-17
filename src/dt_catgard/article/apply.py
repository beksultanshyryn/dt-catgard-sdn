"""Apply a frozen model to the windows of another data set (article protocol, step 4: the fresh test D-fresh).

A model directory is runs/<runs_dir>/<data set>/<model>/seed_XX as written by training.runner (DT-CATGARD and its
ablations: model.pt) or by training.baselines with train.save_models (model.pt of a deep baseline, model.pkl of the
random forest). Everything the model needs comes from its record.json: the configuration, the scaler fitted on its
own training part, the temperature and ε (fitted on its own validation part). Nothing is fitted on the data set it is
applied to. The windows are every window of that data set whose history and forecast target lie inside one run
(data.windows.valid_ends), or the ends given. The output has the format of the model's predictions.csv, so the
evaluation code reads both alike.

    python -m dt_catgard.article.apply <model dir> <data set dir> <out.csv> [--device cpu|cuda] [--ends test]

--ends test applies the model to the test part of its own split (runs/<...>/common/split.npz): that must reproduce
its predictions.csv (the check of this module on the pilot data).
"""
from __future__ import annotations

import argparse
import json
import pickle
import re
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
import torch

from ..calibration.metrics import softmax
from ..config import Config, _merge
from ..data.store import TickDataset
from ..data.windows import Scaler, Split, WindowData, iterate_batches, valid_ends
from ..models.baselines import DEEP_BASELINES, baseline_inputs, window_stats
from ..models.detector import DTCatGard
from ..schema import N_CLASSES
from ..training.trainer import predict, to_device


def config_of(record: Dict) -> Config:
    cfg = Config()
    _merge(cfg, record["config"])
    return cfg


def base_name(name: str) -> str:
    """Model of a run directory name: <model>, <model>_twin, <model>_flow, + _default (article.search.out_name)."""
    return re.sub(r"_(twin|flow)(_default)?$", "", name)


def kind_of(model_dir: Path) -> str:
    """dtcatgard (the full model and its ablations), deep (a deep baseline), graph (the E-GraphSAGE baseline), or
    sklearn (random forest, gradient boosting, rule tree: model.pkl)."""
    name = model_dir.parent.name
    base = base_name(name)
    if name == "dtcatgard" or name.startswith("ablation_"):
        return "dtcatgard"
    if base in DEEP_BASELINES:
        return "deep"
    if base in ("egraphsage", "stgcn"):
        return "graph"
    if base in ("random_forest", "hgb", "rule"):
        return "sklearn"
    if base == "ae":
        return "ae"
    raise ValueError(f"no rule to apply model {name}")


def _frame(ds: TickDataset, ends: np.ndarray, p_raw: Optional[np.ndarray], p_cal: np.ndarray,
           residual: Optional[np.ndarray] = None, clean: Optional[np.ndarray] = None,
           anomaly: Optional[np.ndarray] = None) -> pd.DataFrame:
    df = pd.DataFrame(dict(id=ends, run=ds.run_id[ends], tick=ds.tick[ends], y_true=ds.labels[ends],
                           y_pred=p_cal.argmax(1)))
    if p_raw is not None:
        for k in range(N_CLASSES):
            df[f"p_raw_{k}"] = p_raw[:, k]
    for k in range(N_CLASSES):
        df[f"p_{k}"] = p_cal[:, k]
    if residual is not None:
        df["residual"] = residual
        df["clean_normal"] = clean.astype(int)
        df["anomaly"] = anomaly.astype(int)
    if ds.variant is not None:
        df["variant"] = ds.variant[ends].astype(int)
    return df


def apply_model(model_dir: str, dataset_dir: str, ends: Optional[np.ndarray] = None, device: str = "cpu") -> pd.DataFrame:
    md = Path(model_dir)
    record = json.loads((md / "record.json").read_text())
    if "scaler" not in record:
        raise SystemExit(f"{md}: record.json has no scaler (trained before train.save_models existed)")
    cfg = config_of(record)
    ds = TickDataset.load(dataset_dir)
    scaler = Scaler.from_dict(record["scaler"])
    data = WindowData(ds, scaler, cfg.telemetry.window, cfg.telemetry.horizon)
    if ends is None:
        ends = valid_ends(ds, cfg.telemetry.window, cfg.telemetry.horizon)
    ends = np.asarray(ends)
    kind = kind_of(md)
    dev = torch.device(device)
    t_c = float(record["temperature"])
    if kind == "dtcatgard":
        model = DTCatGard(cfg.model)
        model.load_state_dict(torch.load(md / "model.pt", map_location="cpu"))
        model.to(dev)
        pred = predict(model, data, ends, lambda_z=cfg.train.lambda_z)
        p_raw, p_cal = softmax(pred["logits"]), softmax(pred["logits"], t_c)
        return _frame(ds, ends, p_raw, p_cal, pred["residual"], pred["clean_normal"],
                      pred["residual"] > float(record["epsilon"]))
    inputs = cfg.train.baseline_inputs
    name = base_name(md.parent.name)
    if kind == "ae":
        from .baselines import WindowAE, ae_frame
        z = np.load(md / "ae_ref.npz")
        prm = record.get("params") or {}
        stats = np.concatenate([window_stats(baseline_inputs(b, inputs).numpy()) for b in iterate_batches(data, ends, 2048)])
        model = WindowAE(stats.shape[1], prm.get("hidden", 512), prm.get("code", 64))
        model.load_state_dict(torch.load(md / "model.pt", map_location="cpu"))
        model.to(dev).eval()
        sc = model.score(torch.as_tensor((stats - z["mu"]) / z["sd"], dtype=torch.float32, device=dev))
        u = np.searchsorted(z["ref"], sc, side="left") / max(len(z["ref"]), 1)
        return ae_frame(ds, ends, u)
    if kind in ("deep", "graph"):
        if kind == "deep":
            f_dim = baseline_inputs(data.gather(torch.as_tensor(ends[:1])), inputs).shape[-1]
            model = DEEP_BASELINES[name](f_dim, **_arch(record, name))
            run = lambda b: model(baseline_inputs(b, inputs))          # noqa: E731
        else:
            from .baselines import STGCN, EGraphSAGE, graph_inputs
            nd, ed = graph_inputs(data.gather(torch.as_tensor(ends[:1])), inputs)
            kw = dict(record.get("params") or {})
            if kw.pop("arch", "egraphsage") == "stgcn":
                model = STGCN(nd.shape[-1], ed.shape[-1], nd.shape[2], **kw)
            else:
                model = EGraphSAGE(nd.shape[-1], ed.shape[-1], **kw)
            ei = data.edge_index.to(dev)
            run = lambda b: model(*graph_inputs(b, inputs), ei)        # noqa: E731
        model.load_state_dict(torch.load(md / "model.pt", map_location="cpu"))
        model.to(dev).eval()
        out = []
        with torch.no_grad():
            for b in iterate_batches(data, ends, 1024):
                out.append(run(to_device(b, dev)).cpu().numpy())
        logits = np.concatenate(out)
    else:
        with open(md / "model.pkl", "rb") as fh:
            clf = pickle.load(fh)
        if name == "rule":
            from .baselines import twin_only
            stats = np.concatenate([window_stats(twin_only(b).numpy()) for b in iterate_batches(data, ends, 2048)])
        else:
            stats = np.concatenate([window_stats(baseline_inputs(b, inputs).numpy())
                                    for b in iterate_batches(data, ends, 2048)])
        proba = clf.predict_proba(stats)
        full = np.full((len(proba), N_CLASSES), 1e-6)
        full[:, clf.classes_] = proba + 1e-6
        logits = np.log(full)
    return _frame(ds, ends, softmax(logits), softmax(logits, t_c))      # p_raw: ECE before the temperature


def _arch(record: Dict, name: str) -> Dict:
    """Architecture of a deep baseline from its record (the article's search writes it; none: the defaults)."""
    return record.get("arch") or {}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("dataset_dir")
    ap.add_argument("out")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--ends", default=None, help="'test': the test part of the model's own split (a check)")
    a = ap.parse_args()
    ends = None
    if a.ends == "test":
        ends = Split.load(str(Path(a.model_dir).parent.parent / "common" / "split.npz")).test
    df = apply_model(a.model_dir, a.dataset_dir, ends, a.device)
    df.to_csv(a.out, index=False, float_format="%.6g")
    print(f"{a.out}: {len(df)} windows")


if __name__ == "__main__":
    main()
