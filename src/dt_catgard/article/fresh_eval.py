"""Step 4 of the article protocol: the one-time evaluation of the frozen models on the fresh test D-fresh (and the
descriptive strata D-fresh-repeat and D-fresh-stress), from a freeze manifest.

The manifest (written by `freeze`, committed before this runs) lists every model directory with the sha256 of its
weights file, the data sets, and the roles of the models in the hypotheses. Every model is applied to every data set
(article.apply: the scaler, temperature and ε of the model itself), its predictions are kept (npz), and the measures of
article.measures are computed with the hierarchical block bootstrap (10 000 replicates). The thresholds of FPR 1 % and
0.1 % come from each model's own validation predictions (val_predictions.csv of its training run).

Hypotheses (docs/article_protocol.md, docs/article_log.md): family A (Holm) -- A1 dtcatgard > ablation_R_no_twin,
A2 dtcatgard > best baseline on the same inputs, A3 that baseline on the twin inputs > on traffic only (macro-F1);
family G (Holm) -- G1 and G2 dtcatgard > ablation_R_no_graph by pAUC at FPR <= 1 % and <= 0.1 %. Descriptive: every
measure of every model, LOACO on the episodes of the left-out class, test-retest (the seeds 601-608 recorded twice),
the stress stratum.

    python -m dt_catgard.article.fresh_eval freeze  <manifest.json>      # list models, hash, write the manifest
    python -m dt_catgard.article.fresh_eval run     <manifest.json> <out dir> [--device cuda] [--pilot]

--pilot evaluates on the pilot test part instead (the test split of v2): the check of this script before the freeze.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from ..data.windows import Split
from ..schema import CLASSES, NORMAL
from .apply import apply_model
from .measures import Evaluator

FRESH = {"fresh": "data/article_fresh_fig3_1", "repeat": "data/article_repeat_fig3_1",
         "stress": "data/article_stress_fig3_1"}
MEASURES = ("macro_f1", "mcc", "tpr_at_fpr1", "fpr_at_fpr1", "tpr_at_fpr0.1", "fpr_at_fpr0.1",
            "precision_at_fpr1_prev1", "precision_at_fpr1_prev0.1", "precision_at_fpr0.1_prev1",
            "precision_at_fpr0.1_prev0.1", "pauc_fpr1", "pauc_fpr0.1", "episodes_detected_half",
            "episodes_detected_any", "delay_mean_s", "delay_median_s", "delay_p95_s", "alarms_per_hour", "alarms_per_hour_gap1",
            "alarms_per_hour_gap5", "ece", "fpr_argmax",
            # descriptive, declared before the opening (docs/article_log.md, 31.10 evening)
            "tpr_oracle_fpr1", "tpr_oracle_fpr0.1", "alarms_per_hour_tail0", "alarms_per_hour_tail10",
            "ece_raw")      # ECE before the temperature (protocol, section 3)
AE_UNDEFINED = ("macro_f1", "mcc", "ece", "ece_raw")     # the autoencoder gives attack vs normal only (docs/article_log.md)
CLASS_MEASURES = ("tpr_at_fpr1", "tpr_at_fpr0.1", "tpr_oracle_fpr1", "tpr_oracle_fpr0.1", "pauc_fpr1", "pauc_fpr0.1",
                  "episodes_detected_half")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def weights_file(d: Path) -> Path:
    for n in ("model.pt", "model.pkl"):
        if (d / n).exists():
            return d / n
    raise FileNotFoundError(f"{d}: no model.pt / model.pkl")


def holm(ps: Dict[str, float]) -> Dict[str, float]:
    order = sorted(ps, key=ps.get)
    out, run = {}, 0.0
    for k, name in enumerate(order):
        run = max(run, min(1.0, (len(order) - k) * ps[name]))
        out[name] = run
    return out


def freeze(manifest_path: str, groups: Dict[str, List[str]], roles: Dict[str, str]) -> Dict:
    models = {}
    for name, dirs in groups.items():
        models[name] = []
        for d in dirs:
            d = Path(d)
            w = weights_file(d)
            models[name].append(dict(dir=str(d), file=w.name, sha256=sha256(w),
                                     val=str(d / "val_predictions.csv") if (d / "val_predictions.csv").exists() else None))
    m = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %z"), datasets=FRESH, roles=roles, models=models)
    Path(manifest_path).write_text(json.dumps(m, indent=1))
    return m


def as_recorded(df: pd.DataFrame) -> pd.DataFrame:
    """The applied predictions at the precision of the recorded validation predictions (CSV with %.6g, which give
    the thresholds): a score equal to a threshold then compares on the test as it does on validation. Without it the
    discrete scores of the rule tree put a whole leaf on the other side of the threshold at FPR 0.1 % (4954 windows
    of the pilot test, docs/article_log.md, 01.11)."""
    buf = io.StringIO()
    df.to_csv(buf, index=False, float_format="%.6g")
    buf.seek(0)
    out = pd.read_csv(buf)
    for c in df.columns:                  # a float column of zeros (the autoencoder's p_2..p_4) stays float
        if df[c].dtype.kind == "f":
            out[c] = out[c].astype(np.float64)
    return out


def _predict_all(man: Dict, out: Path, device: str, pilot: bool,
                 only: Optional[List[str]] = None) -> Dict[str, Dict[str, Dict[int, pd.DataFrame]]]:
    """data set -> model -> seed -> predictions (applied once, kept in out/predictions/). `only`: these models only
    (`run --predict-only --models ...`: several processes fill the cache in parallel, then one `run` evaluates)."""
    res: Dict[str, Dict[str, Dict[int, pd.DataFrame]]] = {}
    sets = {"pilot": "data/stand_v2_fig3_1"} if pilot else man["datasets"]
    for sname, sdir in sets.items():
        if not Path(sdir, "ticks.npz").exists():
            print(f"!! data set {sdir} missing, skipped")
            continue
        for fname, h in (man.get("data_sha256") or {}).get(sname, {}).items():   # scripts/article_freeze.py
            if sha256(Path(sdir, fname)) != h:
                raise SystemExit(f"!! {sdir}/{fname}: sha256 differs from the manifest -- the data changed after the freeze")
        res[sname] = {}
        for mname, entries in man["models"].items():
            if only is not None and mname not in only:
                continue
            res[sname][mname] = {}
            for k, e in enumerate(entries):
                d = Path(e["dir"])
                w = d / e["file"]
                if sha256(w) != e["sha256"]:
                    raise SystemExit(f"!! {w}: sha256 differs from the manifest -- the model changed after the freeze")
                ends = None
                if pilot:
                    ends = Split.load(str(d.parent.parent / "common" / "split.npz")).test
                cache = out / "predictions" / sname / mname / f"{k:02d}.npz"
                if cache.exists():
                    z = np.load(cache, allow_pickle=False)
                    df = pd.DataFrame({c: z[c] for c in z.files})
                else:
                    df = as_recorded(apply_model(str(d), sdir, ends, device))
                    cache.parent.mkdir(parents=True, exist_ok=True)
                    part = cache.with_name(cache.stem + ".part.npz")      # atomic: a killed process leaves no cache
                    np.savez_compressed(part, **{c: df[c].to_numpy() for c in df.columns})
                    part.replace(cache)
                res[sname][mname][k] = df
                print(f"{time.strftime('%H:%M:%S')} {sname} {mname} #{k}: {len(df)} windows")
    return res


def _evaluator(preds: Dict[str, Dict[int, pd.DataFrame]], man: Dict, names: List[str], n_boot: int) -> Evaluator:
    models = {}
    for m in names:
        if m not in preds:
            continue
        models[m] = {}
        for k, df in preds[m].items():
            val = man["models"][m][k]["val"]
            if val is None:
                continue
            models[m][k] = (df, pd.read_csv(val))
    return Evaluator({m: v for m, v in models.items() if v}, n_boot=n_boot, seed=0)


def _loaco(preds: Dict[str, Dict[int, pd.DataFrame]]) -> Dict:
    """Models trained without class k: on the episodes of class k, share of episodes with at least half of their
    windows flagged (class != normal or above ε), and the flag rate on the normal windows."""
    from ..experiments.heldout import summarize

    def flag_rate(frames):
        return float(np.mean([((f["y_pred"] != NORMAL) | (f.get("anomaly", 0) == 1))[f["y_true"] == NORMAL].mean()
                              for f in frames]))

    ae = [df for m, seeds in preds.items() if m.startswith("ae") for df in seeds.values()]
    out = {}
    for m, seeds in preds.items():
        if not m.startswith("loaco_"):
            continue
        cls = m[len("loaco_"):]
        own = CLASSES.index(cls)
        frames = list(seeds.values())
        out[cls] = summarize(frames, own)
        out[cls]["normal_flag_rate"] = flag_rate(frames)
        if ae:      # the autoencoder never saw any attack: the same episodes, detected / half detected only
            out[cls]["ae"] = summarize(ae, own)
            out[cls]["ae"]["normal_flag_rate"] = flag_rate(ae)
    return out


def _per_class(ev: Evaluator) -> Dict:
    """Every model (LOACO included), every attack class: CLASS_MEASURES of that class against all normal windows."""
    out = {}
    for m in ev.models:
        s0 = next(iter(ev.rep[m]))
        out[m] = {c: {meas: ev.summary(m, f"{meas}_{c}") for meas in CLASS_MEASURES if f"{meas}_{c}" in ev.rep[m][s0]}
                  for c in CLASSES if c != CLASSES[NORMAL]}
    return out


def _loaco_table(per_class: Dict, roles: Dict) -> Dict:
    """The left-out class of each LOACO model next to the autoencoder (never saw an attack) and the full model."""
    out = {}
    for m in per_class:
        if m.startswith("loaco_"):
            c = m[len("loaco_"):]
            out[c] = {"loaco": per_class[m][c]}
            for other in [x for x in per_class if x.startswith("ae")] + [roles["full"]]:
                if other in per_class:
                    out[c][other] = per_class[other][c]
    return out


def _loaco_scores(preds: Dict[str, Dict[int, pd.DataFrame]], man: Dict, roles: Dict) -> Dict:
    """Unseen-class detection at matched validation FPR (descriptive, point values, mean over seeds). For the left-out
    class c of each LOACO model: the TPR on the windows of c at the thresholds of FPR 1 % and 0.1 % on the normal
    windows of the model's validation part, the FPR these thresholds give on the test normal windows, and the exact
    pAUC (FPR <= 1 %, <= 0.1 %, normalised) of the windows of c against the normal windows. Scores: 1 - p(normal) and
    the forecast residual (DT-CATGARD flags unseen classes by the residual, ε), u = 1 - p(normal) of the autoencoder;
    the full model, which saw class c, alongside."""
    from sklearn.metrics import roc_curve
    from .measures import FPR_LEVELS

    def score(df: pd.DataFrame, kind: str) -> np.ndarray:
        return 1.0 - df["p_0"].to_numpy() if kind == "1-p0" else df[kind].to_numpy()

    def pauc(y: np.ndarray, s: np.ndarray, f: float) -> float:
        fpr, tpr, _ = roc_curve(y, s)
        x = np.r_[fpr[fpr <= f], f]
        return float(np.trapz(np.r_[tpr[fpr <= f], np.interp(f, fpr, tpr)], x) / f)

    out: Dict[str, Dict] = {}
    for lm in [m for m in preds if m.startswith("loaco_")]:
        c = lm[len("loaco_"):]
        k = CLASSES.index(c)
        out[c] = {}
        cand = [(lm, ("1-p0", "residual")), (roles["full"], ("1-p0", "residual"))]
        cand += [(m, ("1-p0",)) for m in preds if m.startswith("ae")]
        for m, kinds in cand:
            for kind in kinds:
                rows = []
                for s, df in preds.get(m, {}).items():
                    val = man["models"][m][s]["val"]
                    if val is None or (kind != "1-p0" and kind not in df):
                        continue
                    v = pd.read_csv(val)
                    sv = score(v.loc[v["y_true"] == NORMAL], kind)
                    st, y = score(df, kind), df["y_true"].to_numpy()
                    sel = (y == k) | (y == NORMAL)
                    r = {}
                    for f in FPR_LEVELS:
                        thr = np.quantile(sv, 1.0 - f)
                        tag = f"{f * 100:g}"
                        r[f"tpr_at_fpr{tag}"] = float((st[y == k] > thr).mean())
                        r[f"fpr_at_fpr{tag}"] = float((st[y == NORMAL] > thr).mean())
                        r[f"pauc_fpr{tag}"] = pauc((y[sel] == k).astype(int), st[sel], f)
                    rows.append(r)
                if rows:
                    out[c][f"{m}:{kind}"] = {key: float(np.mean([x[key] for x in rows])) for key in rows[0]}
    return out


def _per_kind(preds: Dict[str, Dict[int, pd.DataFrame]], man: Dict) -> Dict:
    """Point values (mean over seeds) per attack kind: TPR at the validation threshold of FPR 1 %, pAUC (FPR <= 1 %)
    of the kind's windows against all normal windows, episodes detected (half). Descriptive, no intervals."""
    from ..schema import VARIANTS
    from .measures import _cum, _roc_measures, SCORE_BINS, blocks_of, val_thresholds
    out: Dict[str, Dict] = {}
    for m, seeds in preds.items():
        acc: Dict[str, List[Dict]] = {}
        for k, df in seeds.items():
            val = man["models"][m][k]["val"]
            if val is None or "variant" not in df:
                continue
            df = df.sort_values("id", kind="stable").reset_index(drop=True)
            thr = val_thresholds(pd.read_csv(val))[0.01]
            score = 1.0 - df["p_0"].to_numpy()
            u = np.log(np.clip(score, 1e-7, 1 - 1e-7)) - np.log(np.clip(1.0 - score, 1e-7, 1 - 1e-7))
            hist = lambda sel: np.histogram(u[sel], bins=SCORE_BINS)[0][None, :].astype(float)   # noqa: E731
            y, var = df["y_true"].to_numpy(), df["variant"].to_numpy()
            fpr_c = _cum(hist(y == NORMAL))
            block, _ = blocks_of(df)
            share = np.bincount(block, weights=(df["y_pred"].to_numpy() != NORMAL)) / np.bincount(block)
            for v in np.unique(var[y != NORMAL]):
                sel = (var == v) & (y != NORMAL)
                r: Dict[str, np.ndarray] = {}
                _roc_measures(r, fpr_c, _cum(hist(sel)), "")
                eps = share[np.unique(block[sel])] >= 0.5
                acc.setdefault(VARIANTS[int(v)], []).append(dict(tpr_at_fpr1=float((score[sel] > thr).mean()),
                                                                 pauc_fpr1=float(r["pauc_fpr1"][0]),
                                                                 episodes_detected_half=float(np.mean(eps)),
                                                                 episodes=len(eps), windows=int(sel.sum())))
        out[m] = {v: {key: float(np.mean([x[key] for x in xs])) for key in xs[0]} for v, xs in acc.items()}
    return out


def _counts(ev: Evaluator, preds: Dict[str, Dict[int, pd.DataFrame]], man: Dict) -> Dict:
    """Windows and blocks behind the low-FPR measures: test normal and attack windows and blocks; per model the
    validation normal windows that set the thresholds and how many of them lie above each threshold."""
    from .measures import FPR_LEVELS, val_thresholds
    ref = next(iter(next(iter(preds.values())).values())).sort_values("id", kind="stable")
    normal = ref["y_true"].to_numpy() == NORMAL
    res = dict(test=dict(normal_windows=int(normal.sum()), attack_windows=int((~normal).sum()),
                         normal_blocks=int((ev.label == NORMAL).sum()), attack_blocks=int((ev.label != NORMAL).sum())),
               validation={})
    for m, entries in man["models"].items():
        rows = []
        for e in entries:
            if e["val"] is None:
                continue
            v = pd.read_csv(e["val"])
            s = 1.0 - v.loc[v["y_true"] == NORMAL, "p_0"].to_numpy()
            thr = val_thresholds(v)
            rows.append(dict(normal_windows=int(len(s)), **{f"above_fpr{f * 100:g}": int((s > thr[f]).sum())
                                                              for f in FPR_LEVELS}))
        if rows:
            res["validation"][m] = rows
    return res


def run(manifest_path: str, out_dir: str, device: str = "cpu", pilot: bool = False, n_boot: int = 10000,
        predict_only: bool = False, models: Optional[List[str]] = None) -> Dict:
    man = json.loads(Path(manifest_path).read_text())
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    preds = _predict_all(man, out, device, pilot, models)
    if predict_only:
        return {}
    roles = man["roles"]
    main_set = "pilot" if pilot else "fresh"
    names = [m for m in man["models"] if not m.startswith("loaco_")]
    ev = _evaluator(preds[main_set], man, list(man["models"]), n_boot)
    def has(m, meas):
        return all(meas in ev.point[m][s] for s in ev.point[m])
    table = {m: {meas: (None if (m.startswith("ae") and meas in AE_UNDEFINED) or not has(m, meas) else ev.summary(m, meas))
                     for meas in MEASURES} for m in names if m in ev.models}
    hyp = {}
    A = {"A1": (roles["full"], roles["no_twin"]), "A2": (roles["full"], roles["best_twin"]),
         "A3": (roles["best_twin"], roles["best_flow"])}
    G = {"G1": ("pauc_fpr1",), "G2": ("pauc_fpr0.1",)}
    pa = {}
    for h, (a, b) in A.items():
        if a in ev.models and b in ev.models:
            hyp[h] = ev.compare(a, b, "macro_f1")
            pa[h] = hyp[h]["p_one_sided"]
    for h, adj in holm(pa).items():
        hyp[h]["p_holm"] = adj
    pg = {}
    for h, (meas,) in G.items():
        a, b = roles["full"], roles["no_graph"]
        if a in ev.models and b in ev.models:
            hyp[h] = ev.compare(a, b, meas)
            pg[h] = hyp[h]["p_one_sided"]
    for h, adj in holm(pg).items():
        hyp[h]["p_holm"] = adj
    per_class = _per_class(ev)
    res = dict(manifest=manifest_path, evaluated=time.strftime("%Y-%m-%d %H:%M:%S %z"), set=main_set,
               blocks=int(ev.nb), windows=int(len(ev.ids)), hypotheses=hyp, table=table,
               loaco=_loaco(preds[main_set]), loaco_table=_loaco_table(per_class, roles),
               loaco_scores=_loaco_scores(preds[main_set], man, roles), per_class=per_class,
               per_kind=_per_kind(preds[main_set], man), counts=_counts(ev, preds[main_set], man))
    for extra in ("repeat", "stress"):
        if extra in preds:
            e2 = _evaluator(preds[extra], man, [roles["full"], roles["no_twin"], roles["no_graph"],
                                                roles["best_twin"]], n_boot)
            res[extra] = {m: {meas: e2.summary(m, meas) for meas in MEASURES
                              if all(meas in e2.point[m][s] for s in e2.point[m])} for m in e2.models}
    (out / "summary.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("freeze", "run"))
    ap.add_argument("manifest")
    ap.add_argument("out", nargs="?")
    ap.add_argument("--groups", help="freeze: JSON {model name: [dirs]}")
    ap.add_argument("--roles", help="freeze: JSON {full, no_twin, no_graph, best_twin, best_flow}")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--predict-only", action="store_true", help="run: fill the prediction cache, no evaluation")
    ap.add_argument("--models", nargs="*", default=None, help="run --predict-only: these models of the manifest")
    a = ap.parse_args()
    if a.cmd == "freeze":
        freeze(a.manifest, json.loads(Path(a.groups).read_text()), json.loads(Path(a.roles).read_text()))
    else:
        r = run(a.manifest, a.out, a.device, a.pilot, a.boot, a.predict_only, a.models)
        if not a.predict_only:
            print(json.dumps(r["hypotheses"], indent=1))


if __name__ == "__main__":
    main()
