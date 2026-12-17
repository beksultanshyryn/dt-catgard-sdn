"""Left-out windows over every episode of a series (leave-one-attack-class-out, leave-one-variant-out).

A model trained with data.split.exclude_classes / exclude_variants has seen no window of the left-out
class or kind, neither in training nor in validation (data.windows._exclude); training.runner therefore
also predicts every window of it in the whole data set (heldout_predictions.csv: training and validation
periods and the test part). Here those windows are grouped into episodes (consecutive window ends of one
run) and the rates are pooled over the episodes, with a bootstrap interval that resamples whole episodes:
the overlapping windows of one episode are not independent. With several seeds the per-episode counts are
averaged over the seeds first (the same windows in every seed), so the interval is that of the
seed-averaged model over the episodes of the series.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from ..calibration.metrics import cluster_bootstrap_rate
from ..schema import CLASSES, N_CLASSES, NORMAL


def episode_ids(df: pd.DataFrame) -> np.ndarray:
    """Episode number of every row (rows sorted by id): consecutive ids of one run share a number."""
    ids = df["id"].to_numpy()
    run = df["run"].to_numpy()
    new = np.ones(len(df), dtype=bool)
    new[1:] = (np.diff(ids) != 1) | (run[1:] != run[:-1])
    return np.cumsum(new) - 1


def summarize(frames: List[pd.DataFrame], own: int, variant: Optional[int] = None, n_boot: int = 2000) -> Optional[Dict]:
    """Rates over the windows of class `own` (or of attack kind `variant`, a schema.VARIANTS index) in the
    frames (one per seed): episodes, windows, detected (class != normal or above ε), above ε, as its own
    class -- pooled over the episodes, 95 % interval by resampling episodes -- and the share of episodes
    with at least half of their windows detected."""
    per_seed = []
    key = None
    for df in frames:
        if variant is not None:
            if "variant" not in df:
                return None
            sel = df["variant"].to_numpy() == variant
        else:
            sel = df["y_true"].to_numpy() == own
        d = df.loc[sel].sort_values("id", kind="stable")
        if not len(d):
            return None
        k = d["id"].to_numpy()
        if key is None:
            key = k
        elif len(k) != len(key) or not np.array_equal(k, key):
            raise ValueError("the seeds do not have the same left-out windows (different data sets or splits?)")
        yp = d["y_pred"].to_numpy()
        an = d["anomaly"].to_numpy().astype(bool) if "anomaly" in d else np.zeros(len(d), bool)
        per_seed.append(dict(det=((yp != NORMAL) | an).astype(float), flag=an.astype(float),
                             own=(yp == own).astype(float), pred=yp, ep=episode_ids(d)))
    ep = per_seed[0]["ep"]
    n_ep = np.bincount(ep).astype(float)

    def pooled(name):
        cnt = np.mean([np.bincount(ep, weights=s[name]) for s in per_seed], axis=0)
        return cnt, cluster_bootstrap_rate(cnt, n_ep, n_boot)

    det_cnt, det = pooled("det")
    _, flag = pooled("flag")
    _, own_rate = pooled("own")
    pred = np.concatenate([s["pred"] for s in per_seed])
    return dict(episodes=int(len(n_ep)), windows=int(len(ep)), seeds=len(per_seed), detected=det, flag_rate=flag,
                as_own_class=own_rate, episodes_half_detected=float(((det_cnt / n_ep) >= 0.5).mean()),
                predicted={CLASSES[c]: float((pred == c).mean()) for c in range(N_CLASSES)})


def fmt_rate(r: Optional[Dict]) -> str:
    if not r or r.get("rate") is None or not np.isfinite(r["rate"]):
        return "—"
    if r.get("clusters", 0) <= 1:
        return "%.1f" % (100 * r["rate"])
    return "%.1f [%.1f; %.1f]" % (100 * r["rate"], 100 * r["lo"], 100 * r["hi"])
