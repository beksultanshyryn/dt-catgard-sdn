"""Training of the detector (sections 2.3-2.4, 3.1).

Joint loss: (2.7) on all training windows (with SMOTE windows, supervised
branch only) + λ_g·L2 + forecast_weight · (2.8) on clean normal windows only.
Optimiser AdamW (lr 1e-3, weight decay 1e-4, fig. 3.3), 30 epochs (section 3.1).
Model selection: the epoch with the best validation macro-F1 among epochs whose
validation FPR (normal windows classified as attacks) is <= 1 %; if no epoch
meets the limit, the epoch with the lowest FPR.
"""
from __future__ import annotations

import copy
import re
import time
import warnings
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch

from ..config import Config
from ..data.windows import SmotePlan, Split, WindowData, class_weights, iterate_batches
from ..models.detector import DTCatGard, forecast_residual
from ..models.losses import classification_loss, forecast_loss, l2_penalty
from ..schema import NORMAL
from ..calibration.metrics import false_positive_rate
from sklearn.metrics import f1_score


@dataclass
class TrainResult:
    model: DTCatGard
    history: List[Dict] = field(default_factory=list)
    best_epoch: int = -1
    train_time_s: float = 0.0
    selection: str = ""
    nonfinite_explained: Optional[Dict] = None    # replay of the first batch with a non-finite gradient


def resolve_device(name: str = "auto") -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def to_device(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    if device.type == "cpu":
        return batch
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


@torch.no_grad()
def predict(model: DTCatGard, data: WindowData, ends: np.ndarray, batch_size: int = 512,
            lambda_z: float = 0.5, with_nodes: bool = False) -> Dict[str, np.ndarray]:
    """Run both heads on the windows ending at `ends` (encoder computed once)."""
    model.eval()
    device = next(model.parameters()).device
    edge_index = data.edge_index.to(device)
    logits, resid, node_res, beta = [], [], [], []
    for batch in iterate_batches(data, ends, batch_size, shuffle=False):
        batch = to_device(batch, device)
        out = model(batch["node"], batch["edge"], batch["fresh"], edge_index)
        r = forecast_residual(out, batch["tgt_node"], batch["tgt_node_mask"], batch["tgt_edge"],
                              batch["tgt_edge_mask"], lambda_z, model.cfg.use_twin_state, per_node=with_nodes)
        if with_nodes:
            r, rn = r
            node_res.append(rn.cpu().numpy())
        logits.append(out["logits"].cpu().numpy())
        resid.append(r.cpu().numpy())
        beta.append(out["beta"].cpu().numpy())
    res = dict(ids=np.asarray(ends), y=data.labels[torch.as_tensor(ends)].numpy(),
               logits=np.concatenate(logits) if logits else np.zeros((0, 5)),
               residual=np.concatenate(resid) if resid else np.zeros(0),
               beta=np.concatenate(beta) if beta else np.zeros((0, data.window)),
               clean_normal=data.clean_normal[torch.as_tensor(ends)].numpy())
    if with_nodes:
        res["node_residual"] = np.concatenate(node_res) if node_res else np.zeros((0, data.node.shape[1]))
    return res


MAX_CONSECUTIVE_SKIPS = 10


def guarded_step(model: torch.nn.Module, opt: torch.optim.Optimizer, loss: torch.Tensor, grad_clip: float) -> bool:
    """Backward pass and optimiser step, unless the loss or the gradient norm is not finite: then
    the batch is skipped (returns False) instead of turning every weight into NaN. The callers
    count and log skipped batches. The gradients of a skipped step are described (LAST_NONFINITE)
    as backward left them: clip_grad_norm_ stops before scaling them (error_if_nonfinite), because
    a NaN norm would turn every gradient into NaN and hide where the NaN came from."""
    opt.zero_grad(set_to_none=True)
    if not bool(torch.isfinite(loss)):
        return False
    loss.backward()
    try:
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip if grad_clip else float("inf"),
                                       error_if_nonfinite=True)
    except RuntimeError:
        LAST_NONFINITE.clear()
        LAST_NONFINITE.update(_describe_grads(model))
        opt.zero_grad(set_to_none=True)
        return False
    opt.step()
    return True


# what the last skipped step looked like (for the training journal): the modules whose gradients
# hold NaN or inf (in the order of the parameters, i.e. roughly the forward order), the modules
# whose gradients are finite, and the largest finite gradient value
LAST_NONFINITE: Dict[str, object] = {}


def _module_of(model: torch.nn.Module, name: str) -> str:
    """Parameter name -> module for the journal: gat.0.w1.weight -> gat.0 (a layer of a ModuleList),
    cls_head.1.weight -> cls_head, lstm.weight_ih_l0 -> lstm."""
    parts = name.split(".")
    if len(parts) > 2 and isinstance(getattr(model, parts[0], None), torch.nn.ModuleList):
        return ".".join(parts[:2])
    return parts[0]


def _describe_grads(model: torch.nn.Module) -> Dict[str, object]:
    nan, inf, finite = [], [], []
    biggest, where = 0.0, None
    for name, p in model.named_parameters():
        g = p.grad
        if g is None:
            continue
        mod = _module_of(model, name)
        fin = torch.isfinite(g)
        if bool(torch.isnan(g).any()):
            nan.append(mod)
        elif not bool(fin.all()):
            inf.append(mod)
        else:
            finite.append(mod)
        if bool(fin.any()):
            m = float(g[fin].abs().max())
            if m > biggest:
                biggest, where = m, name
    uniq = lambda xs: list(dict.fromkeys(xs))        # noqa: E731 - keep order, drop repeats
    nan, inf = uniq(nan), uniq(inf)
    finite = [m for m in uniq(finite) if m not in nan and m not in inf]
    return {"nan": nan, "inf": inf, "finite": finite, "max_abs_finite": biggest, "max_param": where,
            "param": (nan + inf + [None])[0], "kind": "nan" if nan else ("inf" if inf else "overflow of the norm")}


def describe_nonfinite(d: Dict[str, object]) -> str:
    """One line for the training journal from _describe_grads / explain_nonfinite."""
    if not d:
        return "gradient"
    parts = []
    if d.get("nan"):
        parts.append("NaN in " + ", ".join(d["nan"]))
    if d.get("inf"):
        parts.append("inf in " + ", ".join(d["inf"]))
    if not d.get("nan") and not d.get("inf"):
        parts.append("norm overflow, every value finite")
    if d.get("finite"):
        parts.append("finite in " + ", ".join(d["finite"]))
    text = "gradient: " + "; ".join(parts) + " (largest finite |g| %.3g%s)" % (
        d.get("max_abs_finite") or 0.0, " in %s" % d["max_param"] if d.get("max_param") else "")
    if d.get("op"):
        text += "; backward op: %s" % d["op"]
    if d.get("where"):
        text += " (forward: %s)" % d["where"]
    if d.get("activations"):
        acts = sorted(d["activations"].items(), key=lambda kv: -kv[1][0])[:3]
        text += "; largest activations " + ", ".join(
            "%s %.3g%s" % (k, v[0], " + %d non-finite" % v[1] if v[1] else "") for k, v in acts)
    if d.get("inputs"):
        text += "; inputs max |x| " + ", ".join("%s %.3g" % kv for kv in d["inputs"].items())
    return text


def _rng_state(device: torch.device):
    return (torch.get_rng_state(), torch.cuda.get_rng_state(device) if device.type == "cuda" else None)


def _set_rng_state(state, device: torch.device) -> None:
    torch.set_rng_state(state[0])
    if state[1] is not None:
        torch.cuda.set_rng_state(state[1], device)


def _watched_modules(model: torch.nn.Module):
    for name, m in model.named_modules():
        if name and name.count(".") <= 1 and not isinstance(m, (torch.nn.ModuleList, torch.nn.Dropout)):
            yield name, m


def _tensors(x):
    if torch.is_tensor(x):
        yield x
    elif isinstance(x, (tuple, list)):
        for y in x:
            yield from _tensors(y)


def explain_nonfinite(model: torch.nn.Module, loss_fn: Callable[[], torch.Tensor], batch: Dict[str, torch.Tensor],
                      rng_before, device: torch.device) -> Dict[str, object]:
    """Replay a batch whose gradient was not finite with the same random numbers (dropout) under
    autograd anomaly detection: the backward function that first returned NaN and the line of the
    forward pass that created it, the largest activation of every module, and the largest input
    value. The model, its gradients and the random number generators are left as they were."""
    rng_after = _rng_state(device)
    _set_rng_state(rng_before, device)
    acts: Dict[str, Tuple[float, int]] = {}

    def hook(name):
        def f(_mod, _inp, out):
            for t in _tensors(out):
                if t.is_floating_point() and t.numel():
                    t = t.detach()
                    fin = torch.isfinite(t)
                    m = float(t[fin].abs().max()) if bool(fin.any()) else 0.0
                    old = acts.get(name, (0.0, 0))
                    acts[name] = (max(old[0], m), old[1] + int((~fin).sum()))
        return f

    hooks = [m.register_forward_hook(hook(name)) for name, m in _watched_modules(model)]
    op, where = None, None
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                with torch.autograd.detect_anomaly(check_nan=True):
                    loss = loss_fn()
                    model.zero_grad(set_to_none=True)
                    if bool(torch.isfinite(loss)):
                        loss.backward()
                        op = "none returned NaN in the replay (inf, or not reproduced)"
                    else:
                        op = "the replayed forward pass gave a non-finite loss"
            except RuntimeError as exc:
                text = str(exc)
                m = re.search(r"Function '(\w+)' returned nan values in its (\d+)\w* output", text)
                op = "%s (output %s)" % (m.group(1), m.group(2)) if m else text.splitlines()[0][:200]
        for w in caught:
            msg = str(w.message)
            if "Traceback of forward call" in msg or "forward call that caused" in msg:
                frames = re.findall(r'File "([^"]*dt_catgard[^"]*)", line (\d+), in (\w+)', msg)
                if frames:
                    where = " <- ".join("%s:%s %s" % (f.split("dt_catgard/")[-1], ln, fn)
                                        for f, ln, fn in list(reversed(frames))[:3])
    finally:
        for h in hooks:
            h.remove()
        model.zero_grad(set_to_none=True)
        _set_rng_state(rng_after, device)
    inputs = {}
    for k in ("node", "edge", "tgt_node", "tgt_edge"):
        v = batch.get(k)
        if torch.is_tensor(v) and v.is_floating_point() and v.numel():
            fin = torch.isfinite(v)
            inputs[k] = float(v[fin].abs().max()) if bool(fin.any()) else float("nan")
    return {"op": op, "where": where, "activations": acts, "inputs": inputs}


def train_model(cfg: Config, data: WindowData, split: Split, seed: int, smote: Optional[SmotePlan] = None,
                log: Callable[[str], None] = print) -> TrainResult:
    tc = cfg.train
    if tc.num_threads:
        torch.set_num_threads(tc.num_threads)
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = resolve_device(tc.device)
    if tc.batches_on_device:
        data = data.to(device)
    model = DTCatGard(cfg.model).to(device)
    edge_index = data.edge_index.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=tc.lr, weight_decay=tc.weight_decay)
    y_train = data.labels[torch.as_tensor(split.train)].numpy()
    y_all = np.concatenate([y_train, smote.y]) if smote is not None and len(smote) else y_train
    cw = torch.from_numpy(class_weights(y_all)).to(device)
    res = TrainResult(model=model)
    best_state, best_key = None, None
    t_start = time.perf_counter()
    stale = 0
    lr_now = tc.lr
    explained = False
    for epoch in range(1, tc.epochs + 1):
        model.train()
        t0 = time.perf_counter()
        tot = dict(loss=0.0, cls=0.0, fc=0.0, n=0)
        skipped = run_skips = restores = 0
        first_bad = None
        # weights at the start of the epoch: if the steps keep failing (every batch gives a
        # non-finite loss), training goes back to them with half the learning rate
        epoch_state = copy.deepcopy(model.state_dict())
        for batch in iterate_batches(data, split.train, tc.batch_size, shuffle=True, seed=seed * 1000 + epoch,
                                     smote=smote):
            batch = to_device(batch, device)

            def losses(batch=batch):
                out = model(batch["node"], batch["edge"], batch["fresh"], edge_index)
                l_cls = classification_loss(out["logits"], batch["y"], cw, tc.focal_gamma, tc.lambda_f)
                r = forecast_residual(out, batch["tgt_node"], batch["tgt_node_mask"], batch["tgt_edge"],
                                      batch["tgt_edge_mask"], tc.lambda_z, cfg.model.use_twin_state)
                l_fc = forecast_loss(r, batch["fc_weight"])
                l2 = l2_penalty(model).to(device)
                return l_cls + tc.lambda_g * l2 + tc.forecast_weight * l_fc, l_cls, l_fc, l2

            rng_before = _rng_state(device) if not explained else None
            loss, l_cls, l_fc, l2 = losses()
            if not guarded_step(model, opt, loss, tc.grad_clip):
                skipped += 1
                run_skips += 1
                if first_bad is None:
                    first_bad = ",".join(name for name, v in (("cls", l_cls), ("fc", l_fc), ("l2", l2))
                                         if not bool(torch.isfinite(v))) or "gradient"
                    if first_bad == "gradient" and LAST_NONFINITE:
                        info = dict(LAST_NONFINITE)
                        if not explained:
                            # once per training run: which backward op made the NaN, and where
                            info.update(explain_nonfinite(model, lambda: losses()[0], batch, rng_before, device))
                            explained = True
                            res.nonfinite_explained = info
                            log(f"  !! epoch {epoch}: first non-finite {describe_nonfinite(info)}")
                        first_bad = describe_nonfinite(dict(LAST_NONFINITE))
                if run_skips >= MAX_CONSECUTIVE_SKIPS:
                    model.load_state_dict(epoch_state)
                    lr_now *= 0.5
                    opt = torch.optim.AdamW(model.parameters(), lr=lr_now, weight_decay=tc.weight_decay)
                    restores += 1
                    run_skips = 0
                continue
            run_skips = 0
            b = len(batch["y"])
            tot["loss"] += loss.item() * b
            tot["cls"] += l_cls.item() * b
            tot["fc"] += l_fc.item() * b
            tot["n"] += b
        val = predict(model, data, split.val, lambda_z=tc.lambda_z)
        pred = val["logits"].argmax(1)
        f1 = float(f1_score(val["y"], pred, average="macro", labels=list(range(5)), zero_division=0))
        fpr = false_positive_rate(val["y"], pred != NORMAL)
        n = max(tot["n"], 1)
        rec = dict(epoch=epoch, loss=tot["loss"] / n, loss_cls=tot["cls"] / n, loss_fc=tot["fc"] / n,
                   val_macro_f1=f1, val_fpr=fpr, val_residual_normal=float(np.median(val["residual"][val["clean_normal"]]))
                   if val["clean_normal"].any() else float("nan"), time_s=time.perf_counter() - t0,
                   skipped_batches=skipped, first_nonfinite=first_bad, restores=restores, lr=lr_now)
        res.history.append(rec)
        log(f"  epoch {epoch:2d}  loss {rec['loss']:.4f} (cls {rec['loss_cls']:.4f}, fc {rec['loss_fc']:.4f})  "
            f"val macro-F1 {f1:.4f}  FPR {fpr:.4f}  [{rec['time_s']:.0f} s]"
            + (f"  !! {skipped} batches skipped (not finite: {first_bad})" if skipped else "")
            + (f"; weights of the epoch start restored {restores}x, lr now {lr_now:g}" if restores else ""))
        key = (fpr <= tc.fpr_limit, f1 if fpr <= tc.fpr_limit else -fpr)
        if best_key is None or key > best_key:
            best_key, best_state, res.best_epoch = key, copy.deepcopy(model.state_dict()), epoch
            stale = 0
        else:
            stale += 1
        if tc.early_stop_patience and stale >= tc.early_stop_patience:
            log(f"  early stop after epoch {epoch}")
            break
    model.load_state_dict(best_state)
    res.selection = ("best validation macro-F1 with FPR <= %.3f" % tc.fpr_limit) if best_key[0] else \
        "no epoch met the FPR limit: lowest validation FPR"
    res.train_time_s = time.perf_counter() - t_start
    return res
