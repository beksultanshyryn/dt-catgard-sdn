"""Training and evaluation of the baselines with the same protocol as DT-CATGARD:
the same windows, split file, seeds, SMOTE plan, loss (2.7), optimiser, epoch
budget and model-selection rule (macro-F1 at validation FPR <= 1 %). The output
files have the same format as DT-CATGARD runs, so all models are compared on
the same test records (one row per window id). With train.baseline_inputs = full
the models get every input of DT-CATGARD and are saved as <model>_twin."""
from __future__ import annotations

import copy
import time
from typing import Callable, Dict, Optional

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

from ..calibration.calibrate import fit_temperature
from ..calibration.metrics import classification_metrics, expected_calibration_error, false_positive_rate, softmax
from ..data.windows import SmotePlan, iterate_batches, smote_plan, class_weights
from ..models.baselines import DEEP_BASELINES, baseline_inputs, window_stats
from ..models.losses import classification_loss
from ..schema import N_CLASSES, NORMAL
from ..utils.repro import environment, git_revision, set_seed, write_json
from .runner import Prepared, rule_predictions, threshold_for_fpr
from .trainer import LAST_NONFINITE, describe_nonfinite, guarded_step, resolve_device, to_device


def _suffix(prep: Prepared) -> str:
    """Name suffix of the baselines on every input of DT-CATGARD (train.baseline_inputs = full)."""
    return "_twin" if prep.cfg.train.baseline_inputs == "full" else ""


def _stats(prep: Prepared, ends: np.ndarray, batch: int = 2048) -> np.ndarray:
    """Window statistics of the baseline input, batch by batch (each row depends on its own window only, so
    the values are those of the whole array; the full inputs of a large topology do not fit at once)."""
    out = []
    for b in iterate_batches(prep.data, ends, batch):
        out.append(window_stats(baseline_inputs(b, prep.cfg.train.baseline_inputs).numpy()))
    return np.concatenate(out)


def _smote_stats(prep: Prepared, plan: SmotePlan, batch: int = 2048) -> np.ndarray:
    out = []
    for s in range(0, len(plan), batch):
        sl = slice(s, s + batch)
        g = prep.data.gather_smote(torch.as_tensor(plan.i1[sl]), torch.as_tensor(plan.i2[sl]),
                                   torch.as_tensor(plan.lam[sl]), torch.as_tensor(plan.y[sl]))
        out.append(window_stats(baseline_inputs(g, prep.cfg.train.baseline_inputs).numpy()))
    return np.concatenate(out) if out else np.zeros((0,))


def _save_model(out, model_obj) -> Dict:
    """train.save_models (article protocol): the fitted model next to its predictions -- a torch module as
    model.pt (state dict), anything else (the random forest) as model.pkl -- with its sha256."""
    import pickle
    from ..utils.repro import sha256_file
    if isinstance(model_obj, torch.nn.Module):
        path = out / "model.pt"
        torch.save(model_obj.state_dict(), path)
    else:
        path = out / "model.pkl"
        with open(path, "wb") as fh:
            pickle.dump(model_obj, fh)
    return dict(file=path.name, sha256=sha256_file(str(path)))


def _save(prep: Prepared, name: str, seed: int, val_logits, test_logits, extra: Dict, log, model_obj=None) -> Dict:
    out = prep.root / name / f"seed_{seed:02d}"
    out.mkdir(parents=True, exist_ok=True)
    weights = _save_model(out, model_obj) if prep.cfg.train.save_models and model_obj is not None else None
    ds, split = prep.ds, prep.split
    yv = ds.labels[split.val]
    yt = ds.labels[split.test]
    t_c = fit_temperature(val_logits, yv)
    pv_cal = softmax(val_logits, t_c)
    pt_raw, pt_cal = softmax(test_logits), softmax(test_logits, t_c)
    thr = threshold_for_fpr(1.0 - pv_cal[yv == NORMAL, NORMAL], prep.cfg.train.fpr_limit)
    bins = prep.cfg.calibration.ece_bins
    metrics = dict(model=name, seed=seed, argmax=classification_metrics(yt, pt_cal),
                   threshold_rule=dict(calibrated=classification_metrics(yt, pt_cal, rule_predictions(pt_cal, thr))
                                       | dict(threshold=thr)),
                   calibration=dict(temperature=t_c, ece_test_before=expected_calibration_error(pt_raw, yt, bins),
                                    ece_test_after=expected_calibration_error(pt_cal, yt, bins)),
                   **extra)
    df = pd.DataFrame(dict(id=split.test, run=ds.run_id[split.test], tick=ds.tick[split.test], y_true=yt,
                           y_pred=pt_cal.argmax(1)))
    for k in range(N_CLASSES):
        df[f"p_{k}"] = pt_cal[:, k]
    df.to_csv(out / "predictions.csv", index=False, float_format="%.6g")
    if prep.cfg.train.save_models:      # article protocol: the validation part gives the FPR thresholds
        dv = pd.DataFrame(dict(id=split.val, run=ds.run_id[split.val], tick=ds.tick[split.val], y_true=yv,
                               y_pred=pv_cal.argmax(1)))
        for k in range(N_CLASSES):
            dv[f"p_{k}"] = pv_cal[:, k]
        dv.to_csv(out / "val_predictions.csv", index=False, float_format="%.6g")
    write_json(str(out / "metrics.json"), metrics)
    write_json(str(out / "record.json"), dict(model=name, seed=seed, split_digest=split.digest(),
                                              dataset_fingerprint=ds.fingerprint(), temperature=t_c,
                                              threshold_calibrated=thr, scaler=prep.scaler.to_dict(), weights=weights,
                                              arch=(extra.get("training") or {}).get("arch"),
                                              params=(extra.get("training") or {}).get("params"),
                                              environment=environment(), code=git_revision(),
                                              config=prep.cfg.to_dict(), started=time.strftime("%Y-%m-%d %H:%M:%S %z")))
    a = metrics["argmax"]
    log(f"[{name} seed {seed}] test macro-F1 {a['macro_f1']:.4f}  acc {a['accuracy']:.4f}  FPR {a['fpr']:.4f}")
    return metrics


def run_random_forest(prep: Prepared, seed: int, log: Callable[[str], None] = print,
                      n_estimators: int = 200, rf_kwargs: Optional[Dict] = None, out_name: Optional[str] = None) -> Dict:
    set_seed(seed)
    cfg, split = prep.cfg, prep.split
    t0 = time.perf_counter()
    xtr = _stats(prep, split.train)
    ytr = prep.ds.labels[split.train]
    if cfg.data.smote.enabled:
        plan = smote_plan(prep.data, split.train, cfg.data.smote.ratio, cfg.data.smote.k, seed)
        if len(plan):
            xtr = np.concatenate([xtr, _smote_stats(prep, plan)])
            ytr = np.concatenate([ytr, plan.y])
    kw = dict(min_samples_leaf=2) | (rf_kwargs or {})       # rf_kwargs: the article's configuration search
    clf = RandomForestClassifier(n_estimators=n_estimators, class_weight="balanced", n_jobs=-1, random_state=seed, **kw)
    clf.fit(xtr, ytr)
    eps = 1e-6
    proba_v = clf.predict_proba(_stats(prep, split.val))
    proba_t = clf.predict_proba(_stats(prep, split.test))
    full_v = np.full((len(proba_v), N_CLASSES), eps)
    full_t = np.full((len(proba_t), N_CLASSES), eps)
    full_v[:, clf.classes_] = proba_v + eps
    full_t[:, clf.classes_] = proba_t + eps
    extra = dict(training=dict(train_time_s=time.perf_counter() - t0, n_estimators=n_estimators,
                               n_features=int(xtr.shape[1])))
    return _save(prep, out_name or "random_forest" + _suffix(prep), seed, np.log(full_v), np.log(full_t), extra, log,
                 model_obj=clf)


def run_deep_baseline(prep: Prepared, name: str, seed: int, log: Callable[[str], None] = print,
                      arch: Optional[Dict] = None, out_name: Optional[str] = None) -> Dict:
    set_seed(seed)
    cfg, split = prep.cfg, prep.split
    tc = cfg.train
    device = resolve_device(tc.device)
    data = prep.data.to(device) if tc.batches_on_device else prep.data
    inputs, out_name = tc.baseline_inputs, out_name or name + _suffix(prep)
    plan = smote_plan(data, split.train, cfg.data.smote.ratio, cfg.data.smote.k, seed) if cfg.data.smote.enabled else None
    f_dim = baseline_inputs(data.gather(torch.as_tensor(split.train[:1])), inputs).shape[-1]
    model = DEEP_BASELINES[name](f_dim, **(arch or {})).to(device)   # arch: the article's configuration search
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
                out.append(model(baseline_inputs(b, inputs)).cpu().numpy())
        return np.concatenate(out)

    for epoch in range(1, tc.epochs + 1):
        model.train()
        skipped, why = 0, None
        for b in iterate_batches(data, split.train, tc.batch_size, shuffle=True, seed=seed * 1000 + epoch, smote=plan):
            b = to_device(b, device)
            loss = classification_loss(model(baseline_inputs(b, inputs)), b["y"], cw, tc.focal_gamma, tc.lambda_f)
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
        if skipped:
            log(f"  [{out_name} seed {seed}] epoch {epoch}: !! {skipped} batches skipped (not finite: {why})")
        key = (fpr <= tc.fpr_limit, f1 if fpr <= tc.fpr_limit else -fpr)
        if best_key is None or key > best_key:
            best_key, best_state, best_epoch = key, copy.deepcopy(model.state_dict()), epoch
    model.load_state_dict(best_state)
    extra = dict(training=dict(best_epoch=best_epoch, train_time_s=time.perf_counter() - t0, history=history,
                               n_parameters=sum(p.numel() for p in model.parameters()), arch=arch))
    return _save(prep, out_name, seed, logits_of(split.val), logits_of(split.test), extra, log, model_obj=model)
