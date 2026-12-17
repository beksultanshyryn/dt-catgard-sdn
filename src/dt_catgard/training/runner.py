"""One experiment run = one seed: train, calibrate on validation, evaluate once on test,
save everything needed to recompute the numbers (section 2.6 run record).

Files of a run (runs/<dataset>/<model>/seed_XX/):
  model.pt            weights (sha256 in record.json)
  predictions.csv     one row per test window: id, run, tick, y_true, y_pred,
                      raw and calibrated probabilities, residual, anomaly flag
  val_predictions.csv the same for the validation part (used for T_c and ε)
  metrics.json        metrics computed from these files
  record.json         config, seed, split digest, scaler, data set fingerprint,
                      T_c, ε, versions, code revision, timings, training history
The split and the scaler are shared by all models (runs/<dataset>/common/).
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Optional

import numpy as np
import pandas as pd
import torch

from ..calibration.calibrate import anomaly_threshold, fit_temperature
from ..calibration.metrics import (classification_metrics, cluster_bootstrap_rate, expected_calibration_error,
                                   false_positive_rate, softmax)
from ..config import Config
from ..data.build import dataset_dir, load_or_build
from ..data.store import TickDataset
from ..data.windows import (Scaler, Split, WindowData, class_indices, episode_segments, exclude_classes,
                            exclude_variants, heldout_ends, variant_indices, random_split, run_split, runs_from,
                            smote_plan, time_split)
from ..schema import CLASSES, N_CLASSES, NORMAL, VARIANTS
from ..utils.repro import environment, git_revision, set_seed, sha256_file, write_json
from .trainer import predict, to_device, train_model


@dataclass
class Prepared:
    cfg: Config
    ds: TickDataset
    split: Split
    scaler: Scaler
    data: WindowData
    root: Path
    # leave-one-attack-class-out / leave-one-variant-out: the left-out class and kind indices and every
    # window of them in the data set (none was in training or validation; data.windows.heldout_ends)
    excluded_classes: tuple = ()
    excluded_variants: tuple = ()
    heldout: Optional[np.ndarray] = None


def prepare(cfg: Config, log: Callable[[str], None] = print) -> Prepared:
    ds = load_or_build(cfg, log=log)
    s = cfg.data.split
    test_runs = None
    if s.test_from is not None:          # hold-out of the later recordings
        test_runs = runs_from(ds, s.test_from)
        if not test_runs:
            raise SystemExit(f"no run of {cfg.data.dataset} at or after {s.test_from}")
    elif s.test_run is not None:          # leave-one-run-out (or, a list: a group of test runs, article protocol)
        test_runs = [int(k) for k in s.test_run] if isinstance(s.test_run, (list, tuple)) else [int(s.test_run)]
    if s.mode not in ("time", "random"):
        raise SystemExit(f"unknown data.split.mode {s.mode!r} (time | random)")
    if s.mode == "random" and test_runs is not None:
        raise SystemExit("data.split.mode = random shuffles windows: no test_run / test_from with it")
    if s.mode == "random":                # control: shuffled windows, no gap (not the method's protocol)
        split = random_split(ds, cfg.telemetry.window, cfg.telemetry.horizon, (s.train, s.val, s.test),
                             s.random_seed)
        log(f"!! control split: windows shuffled (seed {s.random_seed}) and cut {s.train}/{s.val}/{s.test} "
            "with no gap -- neighbouring windows in training and test; not the protocol of the method")
    elif test_runs is None:
        split = time_split(ds, cfg.telemetry.window, cfg.telemetry.horizon, (s.train, s.val, s.test), s.purge)
    else:
        split = run_split(ds, cfg.telemetry.window, cfg.telemetry.horizon, test_runs,
                          s.val / max(s.train + s.val, 1e-9), s.purge)
    excluded = class_indices(s.exclude_classes)
    dropped = None
    if excluded:                           # leave-one-attack-class-out: nothing of these classes in training
        split, dropped = exclude_classes(split, ds, excluded)
        log(f"classes left out of training and validation: {', '.join(CLASSES[k] for k in excluded)} "
            f"({dropped['train']} training and {dropped['val']} validation windows dropped)")
    ex_var = variant_indices(getattr(s, "exclude_variants", None))
    if ex_var:                             # leave-one-variant-out: an attack kind unseen in training
        split, d2 = exclude_variants(split, ds, ex_var)
        dropped = {k: (dropped or {}).get(k, 0) + d2[k] for k in d2}
        log(f"attack kinds left out of training and validation: {', '.join(VARIANTS[k] for k in ex_var)} "
            f"({d2['train']} training and {d2['val']} validation windows dropped)")
    run_dirs = ds.meta.get("run_dirs") or []
    scaler = Scaler.fit(ds, split.part_ticks("train"), cfg.data.scaling.signed_log, cfg.data.scaling.clip)
    data = WindowData(ds, scaler, cfg.telemetry.window, cfg.telemetry.horizon)
    if data.n_nonfinite:
        log(f"!! {data.n_nonfinite} cells marked present hold a non-finite value; treated as masked")
    root = Path(cfg.paths.runs_dir) / cfg.data.dataset
    common = root / "common"
    common.mkdir(parents=True, exist_ok=True)
    split.save(str(common / "split.npz"))
    scaler.save(str(common / "scaler.json"))
    write_json(str(common / "split.json"), dict(
        digest=split.digest(), n_train=len(split.train), n_val=len(split.val), n_test=len(split.test),
        window=split.window, horizon=split.horizon, dataset=dataset_dir(cfg), dataset_fingerprint=ds.fingerprint(),
        nonfinite_cells_masked=data.n_nonfinite, test_run=s.test_run, test_from=s.test_from,
        test_run_dir=(None if s.test_run is None or s.test_from is not None or isinstance(s.test_run, (list, tuple))
                      else (run_dirs or [None] * (int(s.test_run) + 1))[int(s.test_run)]),
        test_run_dirs=None if test_runs is None else [run_dirs[k] if k < len(run_dirs) else None for k in test_runs],
        exclude_classes=[CLASSES[k] for k in excluded] or None, excluded_windows_dropped=dropped,
        exclude_variants=[VARIANTS[k] for k in ex_var] or None,
        mode=s.mode, random_seed=s.random_seed if s.mode == "random" else None,
        class_counts={part: np.bincount(ds.labels[getattr(split, part)], minlength=N_CLASSES).tolist()
                      for part in ("train", "val", "test")}))
    log(f"windows: train {len(split.train)}, val {len(split.val)}, test {len(split.test)}; "
        f"split digest {split.digest()[:12]}")
    held = None
    if excluded or ex_var:
        held = heldout_ends(ds, cfg.telemetry.window, cfg.telemetry.horizon, excluded, ex_var)
        log(f"left-out windows in the whole data set (evaluated as well): {len(held)}")
    return Prepared(cfg, ds, split, scaler, data, root, tuple(excluded), tuple(ex_var), held)


def threshold_for_fpr(score_normal: np.ndarray, limit: float) -> float:
    """Smallest threshold on the attack score with FPR <= limit on normal windows."""
    if len(score_normal) == 0:
        return 0.5
    return float(np.quantile(score_normal, 1.0 - limit, method="higher")) + 1e-12


def rule_predictions(probs: np.ndarray, thr: float) -> np.ndarray:
    """Decision by a probability threshold: attack if 1 − p_normal >= thr, class = argmax over attacks."""
    attack = (1.0 - probs[:, NORMAL]) >= thr
    cls = probs[:, 1:].argmax(1) + 1
    return np.where(attack, cls, NORMAL)


@torch.no_grad()
def measure_latency(model, data: WindowData, ends: np.ndarray, n: int = 200, warmup: int = 20) -> Dict:
    """Wall-clock time of one window through the encoder and both heads (batch of 1)."""
    model.eval()
    device = next(model.parameters()).device
    edge_index = data.edge_index.to(device)
    ends = np.asarray(ends)[: n + warmup]
    times = []
    for i, t in enumerate(ends):
        b = to_device(data.gather(torch.as_tensor([int(t)])), device)
        t0 = time.perf_counter()
        model(b["node"], b["edge"], b["fresh"], edge_index)
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) * 1000.0
        if i >= warmup:
            times.append(dt)
    times = np.asarray(times)
    return dict(mean_ms=float(times.mean()), p95_ms=float(np.percentile(times, 95)), n=int(len(times)),
                device=str(device), threads=torch.get_num_threads())


def _frame(pred: Dict[str, np.ndarray], ds: TickDataset, p_raw: np.ndarray, p_cal: np.ndarray,
           anomaly: Optional[np.ndarray]) -> pd.DataFrame:
    ids = pred["ids"]
    df = pd.DataFrame(dict(id=ids, run=ds.run_id[ids], tick=ds.tick[ids], y_true=pred["y"],
                           y_pred=p_cal.argmax(1)))
    for k in range(N_CLASSES):
        df[f"p_raw_{k}"] = p_raw[:, k]
    for k in range(N_CLASSES):
        df[f"p_{k}"] = p_cal[:, k]
    df["residual"] = pred["residual"]
    df["clean_normal"] = pred["clean_normal"].astype(int)
    if anomaly is not None:
        df["anomaly"] = anomaly.astype(int)
    if ds.variant is not None:      # attack kind of the window's last tick (index into schema.VARIANTS)
        df["variant"] = ds.variant[ids].astype(int)
    return df


def _by_variant(ds: TickDataset, ends, probs: np.ndarray, flagged: np.ndarray, combined: np.ndarray):
    """Per attack kind of the test windows (kind of the window's last tick): windows, share flagged by the
    forecasting branch, share detected (class != normal or flagged), predicted class shares. None for
    data sets without kinds."""
    if ds.variant is None:
        return None
    from ..schema import VARIANTS
    vt = ds.variant[np.asarray(ends)]
    pred = probs.argmax(1)
    out = {}
    for v in np.unique(vt):
        sel = vt == v
        name = VARIANTS[int(v)] if int(v) < len(VARIANTS) else str(int(v))
        out[name] = dict(n=int(sel.sum()), flag_rate=float(flagged[sel].mean()), detected=float(combined[sel].mean()),
                         predicted={CLASSES[k]: float((pred[sel] == k).mean()) for k in range(N_CLASSES)})
    return out


def _heldout_summary(ds: TickDataset, ends, probs: np.ndarray, flagged: np.ndarray, combined: np.ndarray,
                     classes=(), variants=(), n_boot: int = 2000) -> Dict:
    """Every window of the left-out classes or kinds in the data set (Prepared.heldout; none was in
    training or validation), per left-out class (with its kinds) or kind: windows, episodes, share above ε
    (flag_rate), share detected by either branch (class != normal or above ε), share put into its own
    class; these three as pooled rates with a 95 % bootstrap interval over the episodes. Also predicted
    class shares, the share of episodes with at least half of their windows detected and the median and
    smallest share of detected windows of an episode."""
    from ..schema import VARIANTS
    ends = np.asarray(ends)
    order = np.argsort(ends, kind="stable")
    ends, probs, flagged, combined = ends[order], probs[order], flagged[order], combined[order]
    seg = episode_segments(ends, ds.run_id)
    pred = probs.argmax(1)
    lab = ds.labels[ends]
    var = ds.variant[ends] if ds.variant is not None else None

    def group(sel: np.ndarray, own: int):
        if not sel.any():
            return None
        _, inv = np.unique(seg[sel], return_inverse=True)
        n_ep = np.bincount(inv).astype(np.float64)
        det = np.bincount(inv, weights=combined[sel].astype(np.float64))
        flg = np.bincount(inv, weights=flagged[sel].astype(np.float64))
        same = np.bincount(inv, weights=(pred[sel] == own).astype(np.float64))
        share = det / n_ep
        return dict(n=int(sel.sum()), episodes=int(len(n_ep)),
                    flag_rate=cluster_bootstrap_rate(flg, n_ep, n_boot),
                    detected=cluster_bootstrap_rate(det, n_ep, n_boot),
                    as_own_class=cluster_bootstrap_rate(same, n_ep, n_boot),
                    predicted={CLASSES[k]: float((pred[sel] == k).mean()) for k in range(N_CLASSES)},
                    episodes_half_detected=float((share >= 0.5).mean()),
                    episode_detected_median=float(np.median(share)), episode_detected_min=float(share.min()))

    out: Dict = {}
    for k in classes:
        g = group(lab == k, int(k))
        if g is not None and var is not None:
            g["by_variant"] = {VARIANTS[int(v)]: group((lab == k) & (var == v), int(k))
                               for v in np.unique(var[lab == k])}
        out[CLASSES[int(k)]] = g
    if var is not None:
        for v in variants:
            own = CLASSES.index(VARIANTS[int(v)].split(":")[0])
            out[VARIANTS[int(v)]] = group(var == v, own)
    return out


def run_seed(prep: Prepared, seed: int, model_name: str = "dtcatgard", cfg: Optional[Config] = None,
             log: Callable[[str], None] = print, save_model: bool = True) -> Dict:
    cfg = cfg or prep.cfg
    out = prep.root / model_name / f"seed_{seed:02d}"
    out.mkdir(parents=True, exist_ok=True)
    set_seed(seed)
    split, data, ds = prep.split, prep.data, prep.ds
    t0 = time.perf_counter()
    plan = smote_plan(data, split.train, cfg.data.smote.ratio, cfg.data.smote.k, seed) \
        if cfg.data.smote.enabled else None
    log(f"[{model_name} seed {seed}] training on {len(split.train)} windows + "
        f"{0 if plan is None else len(plan)} SMOTE windows")
    tr = train_model(cfg, data, split, seed, plan, log=log)
    model = tr.model
    lz = cfg.train.lambda_z
    val = predict(model, data, split.val, lambda_z=lz, with_nodes=True)
    test = predict(model, data, split.test, lambda_z=lz, with_nodes=True)

    # calibration on the validation part only
    t_c = fit_temperature(val["logits"], val["y"])
    eps = anomaly_threshold(val["residual"][val["clean_normal"]], cfg.calibration.eps_percentile)
    pv_raw, pv_cal = softmax(val["logits"]), softmax(val["logits"], t_c)
    pt_raw, pt_cal = softmax(test["logits"]), softmax(test["logits"], t_c)
    an_val = val["residual"] > eps
    an_test = test["residual"] > eps

    # decision rules
    thr_raw = threshold_for_fpr(1.0 - pv_raw[val["y"] == NORMAL, NORMAL], cfg.train.fpr_limit)
    thr_cal = threshold_for_fpr(1.0 - pv_cal[val["y"] == NORMAL, NORMAL], cfg.train.fpr_limit)
    y = test["y"]
    combined = (pt_cal.argmax(1) != NORMAL) | an_test
    held, held_frame = None, None
    if prep.heldout is not None and len(prep.heldout):
        hp = predict(model, data, prep.heldout, lambda_z=lz)
        ph_raw, ph_cal = softmax(hp["logits"]), softmax(hp["logits"], t_c)
        an_h = hp["residual"] > eps
        held = _heldout_summary(ds, prep.heldout, ph_cal, an_h, (ph_cal.argmax(1) != NORMAL) | an_h,
                                prep.excluded_classes, prep.excluded_variants)
        held_frame = _frame(hp, ds, ph_raw, ph_cal, an_h)
    bins = cfg.calibration.ece_bins
    metrics = dict(
        model=model_name, seed=seed,
        argmax=classification_metrics(y, pt_cal),
        threshold_rule=dict(
            uncalibrated=classification_metrics(y, pt_raw, rule_predictions(pt_raw, thr_raw)) | dict(threshold=thr_raw),
            calibrated=classification_metrics(y, pt_cal, rule_predictions(pt_cal, thr_cal)) | dict(threshold=thr_cal)),
        calibration=dict(temperature=t_c,
                         ece_val_before=expected_calibration_error(pv_raw, val["y"], bins),
                         ece_val_after=expected_calibration_error(pv_cal, val["y"], bins),
                         ece_test_before=expected_calibration_error(pt_raw, y, bins),
                         ece_test_after=expected_calibration_error(pt_cal, y, bins)),
        forecast_branch=dict(
            epsilon=eps, percentile=cfg.calibration.eps_percentile,
            fpr_normal_test=float(an_test[y == NORMAL].mean()) if (y == NORMAL).any() else float("nan"),
            fpr_clean_normal_test=float(an_test[test["clean_normal"]].mean()) if test["clean_normal"].any() else float("nan"),
            flag_rate_by_class={c: float(an_test[y == k].mean()) if (y == k).any() else None
                                for k, c in enumerate(CLASSES)}),
        combined=dict(fpr=false_positive_rate(y, combined),
                      detection_rate=float(combined[y != NORMAL].mean()) if (y != NORMAL).any() else float("nan")),
        by_variant=_by_variant(ds, split.test, pt_cal, an_test, combined),
        heldout_all=held,
        latency=measure_latency(model, data, split.test),
        training=dict(best_epoch=tr.best_epoch, selection=tr.selection, epochs_run=len(tr.history),
                      train_time_s=tr.train_time_s, n_parameters=model.n_parameters()),
    )

    # files
    _frame(test, ds, pt_raw, pt_cal, an_test).to_csv(out / "predictions.csv", index=False, float_format="%.6g")
    _frame(val, ds, pv_raw, pv_cal, an_val).to_csv(out / "val_predictions.csv", index=False, float_format="%.6g")
    if held_frame is not None:     # every window of the left-out classes / kinds (heldout_all)
        held_frame.to_csv(out / "heldout_predictions.csv", index=False, float_format="%.6g")
    np.save(out / "test_node_residual.npy", test["node_residual"].astype(np.float32))
    # per-node residuals of the validation windows: the normal level of every node for locating the victim
    # online (pipeline/online.py, experiments/online_stand.py) comes from here, not from the test part
    np.save(out / "val_node_residual.npy", val["node_residual"].astype(np.float32))
    np.save(out / "test_beta.npy", test["beta"].astype(np.float32))
    weights_hash = None
    if save_model:
        torch.save(model.state_dict(), out / "model.pt")
        weights_hash = sha256_file(str(out / "model.pt"))
    write_json(str(out / "metrics.json"), metrics)
    write_json(str(out / "record.json"), dict(
        model=model_name, seed=seed, config=cfg.to_dict(), split_digest=split.digest(),
        dataset=dataset_dir(cfg), dataset_fingerprint=ds.fingerprint(), scaler=prep.scaler.to_dict(),
        temperature=t_c, epsilon=eps, weights_sha256=weights_hash, history=tr.history,
        nonfinite_explained=tr.nonfinite_explained,
        smote_windows=0 if plan is None else len(plan), environment=environment(), code=git_revision(),
        wall_time_s=time.perf_counter() - t0, started=time.strftime("%Y-%m-%d %H:%M:%S %z")))
    a = metrics["argmax"]
    log(f"[{model_name} seed {seed}] test macro-F1 {a['macro_f1']:.4f}  acc {a['accuracy']:.4f}  "
        f"FPR {a['fpr']:.4f}  T_c {t_c:.2f}  ECE {metrics['calibration']['ece_test_before']:.3f}->"
        f"{metrics['calibration']['ece_test_after']:.3f}  ε {eps:.3f}  "
        f"latency {metrics['latency']['mean_ms']:.1f} ms")
    return metrics
