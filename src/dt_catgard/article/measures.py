"""Measures of the article (docs/article_protocol.md, section 3) with the hierarchical block bootstrap of
experiments/significance.py, on the predictions of any model on any set of windows.

Blocks are consecutive windows of one run with one label: an attack episode or a normal stretch. Every measure is
computed from additive per-block counts, so that a bootstrap replicate is a weighted sum of blocks:
  * confusion counts (25)                        -> macro-F1 (argmax), MCC, FPR of the argmax;
  * windows above the thresholds of FPR 1 % and 0.1 % on the score 1 - p(normal), the thresholds taken from the
    normal windows of the model's own validation part (val_predictions.csv)  -> TPR, FPR, precision at prevalence;
  * per episode block: detected (at least half of its windows called an attack; also: at least one window) and the
    time from its first window to its first window called an attack;
  * per normal block: alarm series (windows called an attack, gaps of at most 2 s merged) and normal time, both
    without the first 5 s after an episode of the same run (protocol: the 5-second tails);
  * ECE (15 bins) of the calibrated probabilities.
Descriptive additions declared before the opening (docs/article_log.md, 31.10 evening): the oracle TPR at a test FPR
of 1 % and 0.1 % (the binned ROC, linear interpolation), alarms per hour with tails of 0 and 10 s, and per attack
class the TPR at the validation thresholds, the pAUC of that class against all normal windows and the episodes
detected (half); the LOACO table reads the per-class measures of the left-out class.
Seeds: the value of a model in a replicate is the mean over the drawn seeds (drawn with replacement, the same seed
draw for every model of a comparison). A comparison A - B is paired: the same blocks and seeds in every replicate.

    from dt_catgard.article.measures import Evaluator
    ev = Evaluator({"dtcatgard": {0: (test_df, val_df), ...}, ...}, n_boot=10000)
    ev.table(); ev.compare("dtcatgard", "ablation_R_no_twin")
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from ..schema import CLASSES, N_CLASSES, NORMAL

TICK_S = 0.1
TAIL_S = 5.0
GAP_S = 2.0
GAP_SENS = (1.0, 5.0)        # sensitivity of the merge gap (descriptive)
TAIL_SENS = (0.0, 10.0)      # sensitivity of the tail after an episode (descriptive)
FPR_LEVELS = (0.01, 0.001)
PREVALENCE = (0.01, 0.001)
ECE_BINS = 15
PAUC_LEVELS = (0.001, 0.01)
SCORE_BINS = np.linspace(-16.0, 16.0, 1025)   # logit of 1 - p(normal)


def blocks_of(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """(block of every row, label of every block): consecutive ids of one run with one label (rows sorted by id)."""
    ids, run, y = df["id"].to_numpy(), df["run"].to_numpy(), df["y_true"].to_numpy()
    new = np.ones(len(df), dtype=bool)
    new[1:] = (np.diff(ids) != 1) | (run[1:] != run[:-1]) | (y[1:] != y[:-1])
    return np.cumsum(new) - 1, y[new]


def val_thresholds(val: pd.DataFrame) -> Dict[float, float]:
    """Thresholds on 1 - p(normal) with the given FPR on the normal windows of the validation part."""
    s = 1.0 - val.loc[val["y_true"] == NORMAL, "p_0"].to_numpy()
    return {f: float(np.quantile(s, 1.0 - f)) for f in FPR_LEVELS}


def block_stats(df: pd.DataFrame, block: np.ndarray, nb: int, thr: Dict[float, float]) -> Dict[str, np.ndarray]:
    y = df["y_true"].to_numpy()
    pred = df["y_pred"].to_numpy()
    p = df[[f"p_{k}" for k in range(N_CLASSES)]].to_numpy()
    score = 1.0 - p[:, NORMAL]
    attack = y != NORMAL
    called = pred != NORMAL
    st: Dict[str, np.ndarray] = {}
    conf = np.zeros((nb, N_CLASSES * N_CLASSES))
    np.add.at(conf, (block, y * N_CLASSES + pred), 1.0)
    st["conf"] = conf
    th = np.zeros((nb, 2 + 2 * len(FPR_LEVELS)))            # attack windows, normal windows, then per level
    np.add.at(th, (block, 0), attack.astype(float))
    np.add.at(th, (block, 1), (~attack).astype(float))
    for i, f in enumerate(FPR_LEVELS):
        above = score > thr[f]
        np.add.at(th, (block, 2 + 2 * i), (attack & above).astype(float))
        np.add.at(th, (block, 3 + 2 * i), (~attack & above).astype(float))
    st["thr"] = th
    # episodes and normal stretches, block by block
    ep = np.zeros((nb, 4))                                  # is episode, detected (half), detected (any), delay s
    # alarm series (gap GAP_S), normal time (s), series (GAP_SENS); then per tail of TAIL_SENS: series, normal time
    al = np.zeros((nb, 2 + len(GAP_SENS) + 2 * len(TAIL_SENS)))
    run = df["run"].to_numpy()
    starts = np.flatnonzero(np.r_[True, block[1:] != block[:-1]])
    ends = np.r_[starts[1:], len(block)]
    prev_attack_end = {}

    def n_series(c, gap_s):
        idx = np.flatnonzero(c)
        gap = int(round(gap_s / TICK_S))
        return 0 if len(idx) == 0 else 1 + int((np.diff(idx) > gap + 1).sum())
    for b0, b1 in zip(starts, ends):
        b = block[b0]
        if attack[b0]:
            c = called[b0:b1]
            ep[b] = (1.0, float(c.mean() >= 0.5), float(c.any()),
                     float(np.argmax(c)) * TICK_S if c.any() else np.nan)
            prev_attack_end[run[b0]] = b1
        else:
            after = prev_attack_end.get(run[b0]) == b0
            c = called[b0 + (int(TAIL_S / TICK_S) if after else 0):b1]
            if len(c):
                al[b, :2 + len(GAP_SENS)] = [n_series(c, GAP_S), len(c) * TICK_S] + [n_series(c, g) for g in GAP_SENS]
            for k, tail in enumerate(TAIL_SENS):
                c = called[b0 + (int(round(tail / TICK_S)) if after else 0):b1]
                if len(c):
                    al[b, 2 + len(GAP_SENS) + 2 * k:4 + len(GAP_SENS) + 2 * k] = [n_series(c, GAP_S), len(c) * TICK_S]
    st["ep"] = ep
    st["alarm"] = al
    lab = np.zeros(nb, dtype=int)
    lab[block] = y
    st["label"] = lab
    u = np.log(np.clip(score, 1e-7, 1 - 1e-7)) - np.log(np.clip(1.0 - score, 1e-7, 1 - 1e-7))
    sb = np.clip(np.searchsorted(SCORE_BINS, u, side="right") - 1, 0, len(SCORE_BINS) - 2)
    hist = np.zeros((nb, 2, len(SCORE_BINS) - 1), dtype=np.float32)
    np.add.at(hist, (block, attack.astype(int), sb), 1.0)
    st["hist"] = hist
    st["ece"] = _ece_bins(p, y, block, nb)
    if "p_raw_0" in df.columns:          # before the temperature (protocol, section 3: ECE before and after)
        st["ece_raw"] = _ece_bins(df[[f"p_raw_{k}" for k in range(N_CLASSES)]].to_numpy(), y, block, nb)
    return st


def _ece_bins(p: np.ndarray, y: np.ndarray, block: np.ndarray, nb: int) -> np.ndarray:
    conf_max = p.max(1)
    correct = (p.argmax(1) == y).astype(float)
    bins = np.minimum((conf_max * ECE_BINS).astype(int), ECE_BINS - 1)
    ece = np.zeros((nb, ECE_BINS, 3))
    np.add.at(ece, (block, bins, 0), 1.0)
    np.add.at(ece, (block, bins, 1), conf_max)
    np.add.at(ece, (block, bins, 2), correct)
    return ece


def _cum(h: np.ndarray) -> np.ndarray:
    """(R, bins) score histograms -> (R, bins + 1) share of windows above each bin edge, from the top (ROC axis)."""
    c = np.cumsum(h[:, ::-1], axis=1) / np.maximum(h.sum(axis=1, keepdims=True), 1e-12)
    return np.concatenate([np.zeros((len(h), 1)), c], axis=1)


def _roc_measures(out: Dict[str, np.ndarray], fpr_c: np.ndarray, tpr_c: np.ndarray, tag: str) -> None:
    """Normalised pAUC (1 = perfect, f/2 = chance) and the oracle TPR at a test FPR of f (linear interpolation)."""
    for f in PAUC_LEVELS:
        x = np.minimum(fpr_c, f)
        area = ((x[:, 1:] - x[:, :-1]) * (tpr_c[:, 1:] + tpr_c[:, :-1]) / 2).sum(axis=1)
        out[f"pauc_fpr{f * 100:g}{tag}"] = area / f
        j = np.minimum((fpr_c <= f).sum(axis=1) - 1, fpr_c.shape[1] - 2)
        r = np.arange(len(fpr_c))
        x0, x1, y0, y1 = fpr_c[r, j], fpr_c[r, j + 1], tpr_c[r, j], tpr_c[r, j + 1]
        t = np.where(x1 > x0, (f - x0) / np.maximum(x1 - x0, 1e-12), 0.0)
        out[f"tpr_oracle_fpr{f * 100:g}{tag}"] = y0 + np.clip(t, 0.0, 1.0) * (y1 - y0)


def measures_from(st: Dict[str, np.ndarray], w: np.ndarray) -> Dict[str, np.ndarray]:
    """(R, n_blocks) block weights -> (R,) per measure."""
    cm = (w @ st["conf"]).reshape(-1, N_CLASSES, N_CLASSES)
    tp = np.einsum("rkk->rk", cm)
    fp = cm.sum(axis=1) - tp
    fn = cm.sum(axis=2) - tp
    den = 2 * tp + fp + fn
    f1 = np.where(den > 0, 2 * tp / np.maximum(den, 1e-12), 0.0)
    n = cm.sum(axis=(1, 2))
    t_k, p_k = cm.sum(axis=2), cm.sum(axis=1)
    c = tp.sum(axis=1)
    num = c * n - (t_k * p_k).sum(axis=1)
    den_mcc = np.sqrt(np.maximum(n ** 2 - (p_k ** 2).sum(axis=1), 0) * np.maximum(n ** 2 - (t_k ** 2).sum(axis=1), 0))
    mcc = np.where(den_mcc > 0, num / np.maximum(den_mcc, 1e-12), 0.0)
    normal = cm[:, NORMAL, :].sum(axis=1)
    out = dict(macro_f1=f1.mean(axis=1), mcc=mcc,
               fpr_argmax=np.where(normal > 0, (normal - cm[:, NORMAL, NORMAL]) / np.maximum(normal, 1e-12), np.nan))
    th = w @ st["thr"]
    for i, f in enumerate(FPR_LEVELS):
        tpr = th[:, 2 + 2 * i] / np.maximum(th[:, 0], 1e-12)
        fpr = th[:, 3 + 2 * i] / np.maximum(th[:, 1], 1e-12)
        tag = f"{f * 100:g}"
        out[f"tpr_at_fpr{tag}"] = tpr
        out[f"fpr_at_fpr{tag}"] = fpr
        for pi in PREVALENCE:
            out[f"precision_at_fpr{tag}_prev{pi * 100:g}"] = (pi * tpr) / np.maximum(pi * tpr + (1 - pi) * fpr, 1e-12)
    ep = st["ep"]
    n_ep = w @ ep[:, 0]
    out["episodes_detected_half"] = (w @ ep[:, 1]) / np.maximum(n_ep, 1e-12)
    out["episodes_detected_any"] = (w @ ep[:, 2]) / np.maximum(n_ep, 1e-12)
    delay = np.where(np.isfinite(ep[:, 3]), ep[:, 3], 0.0)
    has = np.isfinite(ep[:, 3]).astype(float)
    out["delay_mean_s"] = (w @ delay) / np.maximum(w @ has, 1e-12)
    # median and p95 over the detected episodes: weighted quantiles (weights = replicate multiplicities)
    det = np.flatnonzero(np.isfinite(ep[:, 3]) & (ep[:, 0] > 0))
    if len(det):
        order = det[np.argsort(ep[det, 3], kind="stable")]
        vals = ep[order, 3]
        cw = np.cumsum(w[:, order], axis=1)
        tot = np.maximum(cw[:, -1:], 1e-12)
        for q, name in ((0.5, "delay_median_s"), (0.95, "delay_p95_s")):
            k = np.argmax(cw >= q * tot, axis=1)
            out[name] = vals[k]
    else:
        out["delay_median_s"] = out["delay_p95_s"] = np.full(len(w), np.nan)
    al = st["alarm"]
    hours = np.maximum((w @ al[:, 1]) / 3600.0, 1e-12)
    out["alarms_per_hour"] = (w @ al[:, 0]) / hours
    for k, g in enumerate(GAP_SENS):
        out[f"alarms_per_hour_gap{g:g}"] = (w @ al[:, 2 + k]) / hours
    for k, tail in enumerate(TAIL_SENS):
        c0 = 2 + len(GAP_SENS) + 2 * k
        out[f"alarms_per_hour_tail{tail:g}"] = (w @ al[:, c0]) / np.maximum((w @ al[:, c0 + 1]) / 3600.0, 1e-12)
    w32 = w.astype(np.float32)
    hn = w32 @ st["hist"][:, 0, :]
    fpr_c = _cum(hn)
    _roc_measures(out, fpr_c, _cum(w32 @ st["hist"][:, 1, :]), "")
    lab = st["label"]
    for k in range(N_CLASSES):                              # per attack class: these windows against all normal ones
        sel = np.flatnonzero(lab == k)
        if k == NORMAL or not len(sel):
            continue
        tag = f"_{CLASSES[k]}"
        thk = w[:, sel] @ st["thr"][sel]
        for i, f in enumerate(FPR_LEVELS):
            out[f"tpr_at_fpr{f * 100:g}{tag}"] = thk[:, 2 + 2 * i] / np.maximum(thk[:, 0], 1e-12)
        out[f"episodes_detected_half{tag}"] = (w[:, sel] @ ep[sel, 1]) / np.maximum(w[:, sel] @ ep[sel, 0], 1e-12)
        _roc_measures(out, fpr_c, _cum(w32[:, sel] @ st["hist"][sel, 1, :]), tag)
    for key in ("ece", "ece_raw"):
        if key in st:
            e = np.tensordot(w, st[key], axes=(1, 0))
            out[key] = np.abs(e[:, :, 1] - e[:, :, 2]).sum(axis=1) / np.maximum(e[:, :, 0].sum(axis=1), 1e-12)
    return out


def stratified_weights(label: np.ndarray, n_boot: int, rng: np.random.Generator,
                       sizes: Optional[Dict[int, int]] = None) -> np.ndarray:
    w = np.zeros((n_boot, len(label)))
    for c in np.unique(label):
        idx = np.flatnonzero(label == c)
        m = len(idx) if sizes is None else sizes[int(c)]
        w[:, idx] = rng.multinomial(m, np.full(len(idx), 1.0 / len(idx)), size=n_boot)
    return w


class Evaluator:
    """Replicates of every model's measures on one shared set of block and seed draws."""

    def __init__(self, models: Dict[str, Dict[int, Tuple[pd.DataFrame, pd.DataFrame]]], n_boot: int = 10000,
                 seed: int = 0):
        self.models = models
        ref = next(iter(next(iter(models.values())).values()))[0].sort_values("id", kind="stable")
        self.ids = ref["id"].to_numpy()
        self.block, self.label = blocks_of(ref.reset_index(drop=True))
        self.nb = len(self.label)
        self.rng = np.random.default_rng(seed)
        self.seed = seed
        self.n_boot = n_boot
        self.w = stratified_weights(self.label, n_boot, self.rng)
        full = np.ones((1, self.nb))
        self.rep, self.point = {}, {}
        for m, seeds in models.items():
            self.rep[m], self.point[m] = {}, {}
            for s, (test, val) in seeds.items():
                df = test.sort_values("id", kind="stable").reset_index(drop=True)
                if not np.array_equal(df["id"].to_numpy(), self.ids):
                    raise ValueError(f"{m} seed {s}: other windows than the first model")
                st = block_stats(df, self.block, self.nb, val_thresholds(val))
                self.rep[m][s] = measures_from(st, self.w)
                self.point[m][s] = {k: float(v[0]) for k, v in measures_from(st, full).items()}
        self._draws: Dict[Tuple[int, ...], np.ndarray] = {}

    def _seed_draw(self, seeds: Tuple[int, ...]) -> np.ndarray:
        """Seed draws of a seed tuple: their own generator, so that they do not depend on the order of the calls
        or on which other models are evaluated."""
        if seeds not in self._draws:
            g = np.random.default_rng([self.seed, len(seeds), *seeds])
            self._draws[seeds] = g.integers(0, len(seeds), size=(self.n_boot, len(seeds)))
        return self._draws[seeds]

    def value(self, model: str, measure: str, seeds: Optional[Tuple[int, ...]] = None) -> Tuple[float, np.ndarray]:
        seeds = seeds or tuple(sorted(self.models[model]))
        pt = float(np.nanmean([self.point[model][s][measure] for s in seeds]))
        mat = np.stack([self.rep[model][s][measure] for s in seeds])
        d = self._seed_draw(seeds)
        return pt, np.nanmean(mat[d.T, np.arange(self.n_boot)[None, :]], axis=0)

    def summary(self, model: str, measure: str) -> Dict:
        pt, reps = self.value(model, measure)
        return dict(model=model, measure=measure, value=pt, lo=float(np.nanpercentile(reps, 2.5)),
                    hi=float(np.nanpercentile(reps, 97.5)), seeds=len(self.models[model]))

    def compare(self, a: str, b: str, measure: str = "macro_f1") -> Dict:
        """A - B, paired over blocks and over the seeds both models have; one-sided p for A > B."""
        seeds = tuple(sorted(set(self.models[a]) & set(self.models[b])))
        pa, ra = self.value(a, measure, seeds)
        pb, rb = self.value(b, measure, seeds)
        d = ra - rb
        return dict(a=a, b=b, measure=measure, seeds=len(seeds), diff=pa - pb,
                    lo=float(np.nanpercentile(d, 2.5)), hi=float(np.nanpercentile(d, 97.5)),
                    lo_one_sided=float(np.nanpercentile(d, 5.0)),
                    p_one_sided=float(max(np.mean(d <= 0), 1.0 / self.n_boot)))
