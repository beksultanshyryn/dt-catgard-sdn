"""Baselines added by the article protocol (docs/article_protocol.md, section 4), trained with the protocol of the
dissertation's baselines (training.baselines): the same windows, split, seeds, SMOTE plan, class weights, loss (2.7),
epoch budget and selection rule (macro-F1 at validation FPR <= 1 %), the same output files.

  * hgb    -- gradient boosting (sklearn HistGradientBoosting) on the window statistics of the baseline input
              (mean, std, min, max, last tick: the input of the random forest);
  * rule   -- a shallow decision tree (depth 2-4) on the window statistics of the twin signals only (state values
              and freshness, no traffic, no masks): the threshold rules an operator would write;
  * egraphsage -- a graph baseline in the manner of E-GraphSAGE (Lo et al., 2022): per tick, node embeddings from
              the messages of the neighbours concatenated with the edge features, mean aggregation, two layers; the
              graph read out by mean and max over nodes, the window by the mean over ticks. Inputs as the other
              baselines: "full" = every input of DT-CATGARD, "flow" = flow features only.
"""
from __future__ import annotations

import copy
import time
from typing import Callable, Dict, Optional

import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import VarianceThreshold
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier

from ..calibration.metrics import false_positive_rate
from ..data.windows import class_weights, iterate_batches, smote_plan
from ..models.baselines import window_stats
from ..models.losses import classification_loss
from ..schema import (EDGE_FLOW_ONLY_IDX, EDGE_Z_IDX, N_CLASSES, N_EDGE_FEATURES, N_NODE_FEATURES,
                      NODE_FLOW_ONLY_IDX, NODE_Z_IDX, NORMAL)
from ..training.baselines import _save, _smote_stats, _stats
from ..training.runner import Prepared
from ..training.trainer import LAST_NONFINITE, describe_nonfinite, guarded_step, resolve_device, to_device
from ..utils.repro import set_seed


def twin_only(batch: Dict[str, torch.Tensor]) -> torch.Tensor:
    """(B, T, N·12 + E·2 + 1): the normalised twin-state values (no masks) and the freshness, flattened per tick."""
    node, edge, fresh = batch["node"], batch["edge"], batch["fresh"]
    b, t = node.shape[:2]
    nz = node[..., :N_NODE_FEATURES][..., torch.as_tensor(NODE_Z_IDX, device=node.device)]
    ez = edge[..., :N_EDGE_FEATURES][..., torch.as_tensor(EDGE_Z_IDX, device=edge.device)]
    return torch.cat([nz.reshape(b, t, -1), ez.reshape(b, t, -1), fresh.reshape(b, t, 1)], dim=-1)


def _twin_stats(prep: Prepared, ends: np.ndarray, batch: int = 2048) -> np.ndarray:
    return np.concatenate([window_stats(twin_only(b).numpy()) for b in iterate_batches(prep.data, ends, batch)])


def _sk_logits(clf, x: np.ndarray) -> np.ndarray:
    proba = clf.predict_proba(x)
    full = np.full((len(proba), N_CLASSES), 1e-6)
    full[:, clf.classes_] = proba + 1e-6
    return np.log(full)


def _smote_rows(prep: Prepared, seed: int, xtr: np.ndarray, ytr: np.ndarray, twin: bool = False):
    cfg = prep.cfg
    if not cfg.data.smote.enabled:
        return xtr, ytr
    plan = smote_plan(prep.data, prep.split.train, cfg.data.smote.ratio, cfg.data.smote.k, seed)
    if not len(plan):
        return xtr, ytr
    if twin:
        rows = []
        for s in range(0, len(plan), 2048):
            sl = slice(s, s + 2048)
            g = prep.data.gather_smote(torch.as_tensor(plan.i1[sl]), torch.as_tensor(plan.i2[sl]),
                                       torch.as_tensor(plan.lam[sl]), torch.as_tensor(plan.y[sl]))
            rows.append(window_stats(twin_only(g).numpy()))
        extra = np.concatenate(rows)
    else:
        extra = _smote_stats(prep, plan)
    return np.concatenate([xtr, extra]), np.concatenate([ytr, plan.y])


_CACHE: Dict = {}


def _features(prep: Prepared, seed: int, kind: str):
    """(x_train with the SMOTE rows of `seed`, y_train, x_val, x_test) of the window statistics -- kind "base": the
    baseline input (train.baseline_inputs), "twin": the twin signals only -- computed once per process."""
    key = (id(prep.data), prep.cfg.train.baseline_inputs if kind == "base" else "twin", seed)
    if key not in _CACHE:
        split = prep.split
        stats = _stats if kind == "base" else _twin_stats
        xtr, ytr = _smote_rows(prep, seed, stats(prep, split.train), prep.ds.labels[split.train], twin=kind == "twin")
        _CACHE.clear()
        _CACHE[key] = (xtr, ytr, stats(prep, split.val), stats(prep, split.test))
    return _CACHE[key]


def _fit_save(prep: Prepared, seed: int, clf, kind: str, out_name: str, params: Dict, log) -> Dict:
    t0 = time.perf_counter()
    xtr, ytr, xv, xt = _features(prep, seed, kind)
    clf.fit(xtr, ytr)
    extra = dict(training=dict(train_time_s=time.perf_counter() - t0, params=params, n_features=int(xtr.shape[1])))
    if hasattr(clf, "get_n_leaves"):
        extra["training"]["n_leaves"] = int(clf.get_n_leaves())
    return _save(prep, out_name, seed, _sk_logits(clf, xv), _sk_logits(clf, xt), extra, log, model_obj=clf)


def run_rf(prep: Prepared, seed: int, params: Dict, out_name: str, log: Callable[[str], None] = print) -> Dict:
    """The random forest of the dissertation (training.baselines.run_random_forest) with the searched parameters."""
    set_seed(seed)
    kw = dict(params)
    clf = RandomForestClassifier(n_estimators=kw.pop("n_estimators", 200), class_weight="balanced", n_jobs=-1,
                                 random_state=seed, **kw)
    return _fit_save(prep, seed, clf, "base", out_name, params, log)


def run_hgb(prep: Prepared, seed: int, params: Dict, out_name: str, log: Callable[[str], None] = print) -> Dict:
    """The columns constant on the training part are dropped first (docs/article_log.md, 01.11): no split can use them,
    so the predictions are those of the boosting on all columns (checked: max |dp| 0.0), and training is faster."""
    set_seed(seed)
    clf = make_pipeline(VarianceThreshold(0.0), HistGradientBoostingClassifier(
        class_weight="balanced", random_state=seed, early_stopping=False, **params))
    return _fit_save(prep, seed, clf, "base", out_name, params, log)


def run_rule(prep: Prepared, seed: int, params: Dict, out_name: str, log: Callable[[str], None] = print) -> Dict:
    set_seed(seed)
    clf = DecisionTreeClassifier(class_weight="balanced", random_state=seed, **params)
    return _fit_save(prep, seed, clf, "twin", out_name, params, log)


class EGraphSAGE(nn.Module):
    """Window classifier from per-tick E-GraphSAGE embeddings (see the module docstring)."""

    def __init__(self, node_in: int, edge_in: int, hidden: int = 64, layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.proj = nn.Linear(node_in, hidden)
        self.msg = nn.ModuleList([nn.Linear(hidden + edge_in, hidden) for _ in range(layers)])
        self.upd = nn.ModuleList([nn.Linear(2 * hidden, hidden) for _ in range(layers)])
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(hidden, N_CLASSES))

    def forward(self, node: torch.Tensor, edge: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        src, dst = edge_index[0], edge_index[1]
        n = node.shape[2]
        deg = torch.zeros(n, device=node.device).index_add_(0, dst, torch.ones_like(dst, dtype=torch.float))
        deg = deg.clamp(min=1.0).view(1, 1, n, 1)
        x = torch.relu(self.proj(node))
        for msg, upd in zip(self.msg, self.upd):
            m = torch.relu(msg(torch.cat([x[:, :, src], edge], dim=-1)))
            agg = torch.zeros_like(x).index_add_(2, dst, m) / deg
            x = self.drop(torch.relu(upd(torch.cat([x, agg], dim=-1))))
        g = torch.cat([x.mean(2), x.amax(2)], dim=-1)
        return self.head(g.mean(1))


class _TemporalGLU(nn.Module):
    def __init__(self, c_in: int, c_out: int, kt: int):
        super().__init__()
        self.conv = nn.Conv2d(c_in, 2 * c_out, (kt, 1), padding=(kt - 1, 0))
        self.kt = kt

    def forward(self, x):                      # (B, C, T, N), causal: the padded end is cut
        h = self.conv(x)[:, :, : x.shape[2]]
        a, b = h.chunk(2, dim=1)
        return a * torch.sigmoid(b)


class STGCN(nn.Module):
    """Window classifier in the manner of STGCN (Yu et al., IJCAI 2018), the family of the closest SDN works (Cao et
    al. 2022, LR-STGCN 2025): ST-Conv blocks of gated temporal convolution, Chebyshev graph convolution of order ks
    over the symmetric normalised adjacency, gated temporal convolution and layer norm; read-out by mean and max over
    nodes and ticks. Edge features (link statistics) are averaged onto their end nodes, so that the model sees the
    inputs the other graph models see."""

    def __init__(self, node_in: int, edge_in: int, n_nodes: int, channels: int = 64, blocks: int = 2, kt: int = 3,
                 ks: int = 3, dropout: float = 0.1):
        super().__init__()
        self.ks = ks
        c_in = node_in + edge_in
        self.t1 = nn.ModuleList()
        self.theta = nn.ParameterList()
        self.t2 = nn.ModuleList()
        self.norm = nn.ModuleList()
        for b in range(blocks):
            self.t1.append(_TemporalGLU(c_in if b == 0 else channels, channels, kt))
            self.theta.append(nn.Parameter(torch.randn(ks, channels, channels // 4) * (1.0 / channels) ** 0.5))
            self.t2.append(_TemporalGLU(channels // 4, channels, kt))
            self.norm.append(nn.LayerNorm([n_nodes, channels]))
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(nn.Linear(2 * channels, channels), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(channels, N_CLASSES))
        self._lap = None

    def _cheb(self, edge_index: torch.Tensor, n: int, device) -> torch.Tensor:
        if self._lap is None or self._lap.device != device:
            a = torch.zeros(n, n, device=device)
            a[edge_index[0], edge_index[1]] = 1.0
            a = ((a + a.T) > 0).float()
            d = a.sum(1).clamp(min=1.0).pow(-0.5)
            lap = torch.eye(n, device=device) - d[:, None] * a * d[None, :]
            lap = lap - torch.eye(n, device=device)          # scaled Laplacian, lambda_max ~ 2
            t = [torch.eye(n, device=device), lap]
            for _ in range(2, self.ks):
                t.append(2 * lap @ t[-1] - t[-2])
            self._lap = torch.stack(t[: self.ks])             # (ks, N, N)
        return self._lap

    def forward(self, node: torch.Tensor, edge: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        b, t, n, _ = node.shape
        src, dst = edge_index[0], edge_index[1]
        deg = torch.zeros(n, device=node.device).index_add_(0, dst, torch.ones_like(dst, dtype=torch.float))
        eagg = torch.zeros(b, t, n, edge.shape[-1], device=node.device).index_add_(2, dst, edge)
        eagg = eagg / deg.clamp(min=1.0).view(1, 1, n, 1)
        x = torch.cat([node, eagg], dim=-1).permute(0, 3, 1, 2)      # (B, C, T, N)
        cheb = self._cheb(edge_index, n, node.device)
        for t1, theta, t2, norm in zip(self.t1, self.theta, self.t2, self.norm):
            h = t1(x)                                                 # (B, C, T, N)
            g = torch.einsum("knm,bctm->bkctn", cheb, h)              # Chebyshev terms
            h = torch.relu(torch.einsum("bkctn,kcd->bdtn", g, theta))
            h = t2(h)
            x = self.drop(norm(h.permute(0, 2, 3, 1)).permute(0, 3, 1, 2))
        r = torch.cat([x.mean(dim=(2, 3)), x.amax(dim=(2, 3))], dim=-1)
        return self.head(r)


def graph_inputs(batch: Dict[str, torch.Tensor], inputs: str):
    """(node, edge) of the graph baseline: "full" = values and masks of every feature (and the freshness on every
    node), "flow" = the flow features only (values)."""
    node, edge = batch["node"], batch["edge"]
    if inputs == "full":
        fresh = batch["fresh"][:, :, None, None].expand(-1, -1, node.shape[2], 1)
        return torch.cat([node, fresh], dim=-1), edge
    if inputs == "flow":
        nv = node[..., :N_NODE_FEATURES][..., torch.as_tensor(NODE_FLOW_ONLY_IDX, device=node.device)]
        ev = edge[..., :N_EDGE_FEATURES][..., torch.as_tensor(EDGE_FLOW_ONLY_IDX, device=edge.device)]
        return nv, ev
    raise ValueError(inputs)


def run_graph_baseline(prep: Prepared, seed: int, params: Dict, out_name: str,
                       log: Callable[[str], None] = print) -> Dict:
    """params: hidden, layers, dropout (architecture) -- lr, weight_decay, batch_size, epochs come from prep.cfg."""
    set_seed(seed)
    cfg, split = prep.cfg, prep.split
    tc = cfg.train
    device = resolve_device(tc.device)
    data = prep.data.to(device) if tc.batches_on_device else prep.data
    inputs = tc.baseline_inputs
    plan = smote_plan(data, split.train, cfg.data.smote.ratio, cfg.data.smote.k, seed) if cfg.data.smote.enabled else None
    probe = graph_inputs(data.gather(torch.as_tensor(split.train[:1])), inputs)
    kw = dict(params)
    if kw.pop("arch", "egraphsage") == "stgcn":
        model = STGCN(probe[0].shape[-1], probe[1].shape[-1], probe[0].shape[2], **kw).to(device)
    else:
        model = EGraphSAGE(probe[0].shape[-1], probe[1].shape[-1], **kw).to(device)
    ei = data.edge_index.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=tc.lr, weight_decay=tc.weight_decay)
    ytr = data.labels[torch.as_tensor(split.train)].numpy()
    cw = torch.from_numpy(class_weights(np.concatenate([ytr, plan.y]) if plan is not None and len(plan) else ytr)).to(device)
    best_key, best_state, best_epoch, history = None, None, -1, []
    t0 = time.perf_counter()

    def logits_of(ends):
        model.eval()
        out = []
        with torch.no_grad():
            for b in iterate_batches(data, ends, 1024):
                b = to_device(b, device)
                out.append(model(*graph_inputs(b, inputs), ei).cpu().numpy())
        return np.concatenate(out)

    for epoch in range(1, tc.epochs + 1):
        model.train()
        skipped, why = 0, None
        for b in iterate_batches(data, split.train, tc.batch_size, shuffle=True, seed=seed * 1000 + epoch, smote=plan):
            b = to_device(b, device)
            loss = classification_loss(model(*graph_inputs(b, inputs), ei), b["y"], cw, tc.focal_gamma, tc.lambda_f)
            if not guarded_step(model, opt, loss, tc.grad_clip):
                skipped += 1
                if why is None:
                    why = "loss" if not bool(torch.isfinite(loss)) else describe_nonfinite(dict(LAST_NONFINITE))
        lv = logits_of(split.val)
        yv = data.labels[torch.as_tensor(split.val)].numpy()
        pred = lv.argmax(1)
        f1 = float(f1_score(yv, pred, average="macro", labels=list(range(N_CLASSES)), zero_division=0))
        fpr = false_positive_rate(yv, pred != NORMAL)
        history.append(dict(epoch=epoch, val_macro_f1=f1, val_fpr=fpr, skipped_batches=skipped, first_nonfinite=why))
        key = (fpr <= tc.fpr_limit, f1 if fpr <= tc.fpr_limit else -fpr)
        if best_key is None or key > best_key:
            best_key, best_state, best_epoch = key, copy.deepcopy(model.state_dict()), epoch
    model.load_state_dict(best_state)
    extra = dict(training=dict(best_epoch=best_epoch, train_time_s=time.perf_counter() - t0, history=history,
                               params=params, n_parameters=sum(p.numel() for p in model.parameters())))
    return _save(prep, out_name, seed, logits_of(split.val), logits_of(split.test), extra, log, model_obj=model)


class WindowAE(nn.Module):
    """MLP autoencoder on window statistics (the unseen-attack baseline; docs/article_log.md, 31.10)."""

    def __init__(self, d: int, hidden: int = 512, code: int = 64):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Linear(hidden, code), nn.ReLU())
        self.dec = nn.Sequential(nn.Linear(code, hidden), nn.ReLU(), nn.Linear(hidden, d))

    def forward(self, x):
        return self.dec(self.enc(x))

    def score(self, x: torch.Tensor, batch: int = 4096) -> np.ndarray:
        out = []
        with torch.no_grad():
            for s in range(0, len(x), batch):
                xb = x[s:s + batch]
                out.append(((self(xb) - xb) ** 2).mean(dim=1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros(0)


def ae_frame(ds, ends: np.ndarray, u: np.ndarray, thr: float = 0.99):
    """Prediction frame of the autoencoder: p(normal) = 1 - u, the attack 'class' 1 stands for any attack."""
    import pandas as pd
    df = pd.DataFrame(dict(id=ends, run=ds.run_id[ends], tick=ds.tick[ends], y_true=ds.labels[ends],
                           y_pred=np.where(u > thr, 1, NORMAL)))
    df["p_0"] = 1.0 - u
    df["p_1"] = u
    for k in range(2, N_CLASSES):
        df[f"p_{k}"] = 0.0
    df["anomaly"] = (u > thr).astype(int)
    if ds.variant is not None:
        df["variant"] = ds.variant[ends].astype(int)
    return df


def run_ae(prep: Prepared, seed: int, params: Dict, out_name: str, log: Callable[[str], None] = print) -> Dict:
    import json as _json
    from ..utils.repro import sha256_file, write_json
    set_seed(seed)
    split, ds = prep.split, prep.ds
    xtr_all, ytr_all, xv, xt = _features(prep, seed, "base")
    n_real = len(split.train)
    xtr = xtr_all[:n_real][ytr_all[:n_real] == NORMAL]            # normal training windows only, no SMOTE
    mu, sd = xtr.mean(0), xtr.std(0) + 1e-6
    dev = resolve_device(prep.cfg.train.device)
    t = lambda a: torch.as_tensor((a - mu) / sd, dtype=torch.float32, device=dev)   # noqa: E731
    model = WindowAE(xtr.shape[1], params.get("hidden", 512), params.get("code", 64)).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=params.get("lr", 1e-3))
    X = t(xtr)
    g = torch.Generator(device="cpu").manual_seed(seed)
    t0 = time.perf_counter()
    for epoch in range(params.get("epochs", 20)):
        perm = torch.randperm(len(X), generator=g)
        for s in range(0, len(X), params.get("batch_size", 512)):
            xb = X[perm[s:s + params.get("batch_size", 512)].to(dev)]
            loss = ((model(xb) - xb) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    yv = ds.labels[split.val]
    sv = model.score(t(xv))
    ref = np.sort(sv[yv == NORMAL])                                   # validation normal scores
    to_u = lambda sc: np.searchsorted(ref, sc, side="left") / max(len(ref), 1)   # noqa: E731
    out = prep.root / out_name / f"seed_{seed:02d}"
    out.mkdir(parents=True, exist_ok=True)
    ae_frame(ds, split.test, to_u(model.score(t(xt)))).to_csv(out / "predictions.csv", index=False, float_format="%.6g")
    ae_frame(ds, split.val, to_u(sv)).to_csv(out / "val_predictions.csv", index=False, float_format="%.6g")
    torch.save(model.state_dict(), out / "model.pt")
    np.savez_compressed(out / "ae_ref.npz", mu=mu, sd=sd, ref=ref)
    rec = dict(model=out_name, seed=seed, params=params, temperature=1.0, scaler=prep.scaler.to_dict(),
               config=prep.cfg.to_dict(), split_digest=split.digest(), train_normal_windows=int(len(xtr)),
               weights=dict(file="model.pt", sha256=sha256_file(str(out / "model.pt"))),
               ref_sha256=sha256_file(str(out / "ae_ref.npz")), train_time_s=time.perf_counter() - t0)
    write_json(str(out / "record.json"), rec)
    write_json(str(out / "metrics.json"), dict(model=out_name, seed=seed, train_normal_windows=int(len(xtr))))
    log(f"[{out_name} seed {seed}] autoencoder trained on {len(xtr)} normal windows")
    return rec
