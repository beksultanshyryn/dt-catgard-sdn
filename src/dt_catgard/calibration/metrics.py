"""Metrics: macro-F1, FPR, ROC/PR, expected calibration error (2.21), bootstrap CI."""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             precision_recall_fscore_support, roc_auc_score)

from ..schema import CLASSES, N_CLASSES, NORMAL


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = logits / temperature
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def expected_calibration_error(probs: np.ndarray, y: np.ndarray, bins: int = 15) -> float:
    """ECE: predictions are binned by confidence; in each bin the mean confidence is
    compared with the accuracy; differences are averaged with bin-size weights."""
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == y).astype(np.float64)
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    n = len(y)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if m.any():
            ece += m.sum() / n * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def false_positive_rate(y: np.ndarray, attack_pred: np.ndarray) -> float:
    normal = y == NORMAL
    return float(attack_pred[normal].mean()) if normal.any() else float("nan")


def classification_metrics(y: np.ndarray, probs: np.ndarray, pred: Optional[np.ndarray] = None) -> Dict:
    pred = probs.argmax(axis=1) if pred is None else pred
    labels = list(range(N_CLASSES))
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=labels, zero_division=0)
    attack_score = 1.0 - probs[:, NORMAL]
    is_attack = (y != NORMAL).astype(int)
    out = dict(
        accuracy=float(accuracy_score(y, pred)),
        macro_f1=float(np.mean(f)),
        fpr=false_positive_rate(y, pred != NORMAL),
        detection_rate=float((pred[y != NORMAL] != NORMAL).mean()) if (y != NORMAL).any() else float("nan"),
        per_class={c: dict(precision=float(p[i]), recall=float(r[i]), f1=float(f[i]), support=int(s[i]))
                   for i, c in enumerate(CLASSES)},
        confusion=confusion_matrix(y, pred, labels=labels).tolist(),
    )
    if 0 < is_attack.sum() < len(is_attack):
        out["roc_auc"] = float(roc_auc_score(is_attack, attack_score))
        out["pr_auc"] = float(average_precision_score(is_attack, attack_score))
    present = [k for k in labels if (y == k).any()]
    if len(present) == N_CLASSES:
        out["roc_auc_ovr_macro"] = float(roc_auc_score(y, probs, multi_class="ovr", average="macro"))
    return out


def cluster_bootstrap_rate(num: Sequence[float], den: Sequence[float], n_boot: int = 2000, alpha: float = 0.05,
                           seed: int = 0) -> Dict:
    """Pooled rate sum(num) / sum(den) over clusters (e.g. attack episodes: num = detected windows, den =
    windows) and its percentile bootstrap (1 − alpha) interval, resampling whole clusters, so that the
    dependence of the overlapping windows of one episode is kept."""
    num = np.asarray(num, dtype=np.float64)
    den = np.asarray(den, dtype=np.float64)
    if len(den) == 0 or den.sum() <= 0:
        return dict(rate=float("nan"), lo=float("nan"), hi=float("nan"), clusters=int(len(den)))
    rate = float(num.sum() / den.sum())
    if len(den) == 1:
        return dict(rate=rate, lo=rate, hi=rate, clusters=1)
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(len(den), np.full(len(den), 1.0 / len(den)), size=n_boot).astype(np.float64)
    r = (counts @ num) / np.maximum(counts @ den, 1e-12)
    return dict(rate=rate, lo=float(np.quantile(r, alpha / 2)), hi=float(np.quantile(r, 1 - alpha / 2)),
                clusters=int(len(den)))


def bootstrap_ci(values: Sequence[float], n_boot: int = 10000, alpha: float = 0.05, seed: int = 0) -> Dict:
    """Mean and percentile bootstrap (1 − alpha) interval over runs."""
    v = np.asarray([x for x in values if x is not None and not np.isnan(x)], dtype=np.float64)
    if len(v) == 0:
        return dict(mean=float("nan"), lo=float("nan"), hi=float("nan"), n=0)
    if len(v) == 1:
        return dict(mean=float(v[0]), lo=float(v[0]), hi=float(v[0]), n=1)
    rng = np.random.default_rng(seed)
    means = rng.choice(v, size=(n_boot, len(v)), replace=True).mean(axis=1)
    return dict(mean=float(v.mean()), lo=float(np.quantile(means, alpha / 2)),
                hi=float(np.quantile(means, 1 - alpha / 2)), n=int(len(v)))
