"""Figures drawn only from saved files (prediction CSVs, metrics, logs).

Nothing here is computed from formulas or typed-in numbers: every curve is
recomputed from the per-window predictions of a run, and every bar from the
metrics files of the runs. captions.json records which files each figure used.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve  # noqa: E402

from ..calibration.metrics import bootstrap_ci  # noqa: E402
from ..config import Config  # noqa: E402
from ..models.baselines import BASELINE_DISPLAY  # noqa: E402
from ..schema import CLASS_DISPLAY, CLASSES, N_CLASSES  # noqa: E402

DPI = 160


def _pred(root: Path, model: str, seed: int = 0) -> Optional[pd.DataFrame]:
    p = root / model / f"seed_{seed:02d}" / "predictions.csv"
    return pd.read_csv(p) if p.exists() else None


def _attack_score(df: pd.DataFrame) -> np.ndarray:
    return 1.0 - df["p_0"].to_numpy()


def fig_roc_pr(root: Path, out: Path, models: List[str], seed: int, captions: Dict) -> None:
    fig_r, ax_r = plt.subplots(figsize=(6.4, 5.0))
    fig_p, ax_p = plt.subplots(figsize=(6.4, 5.0))
    used = []
    for m in models:
        df = _pred(root, m, seed)
        if df is None:
            continue
        y = (df["y_true"].to_numpy() != 0).astype(int)
        s = _attack_score(df)
        fpr, tpr, _ = roc_curve(y, s)
        auc = roc_auc_score(y, s)
        ax_r.plot(fpr, tpr, lw=1.6, label=f"{BASELINE_DISPLAY.get(m, m)} (AUC = {auc:.4f})")
        prec, rec, _ = precision_recall_curve(y, s)
        ap = average_precision_score(y, s)
        ax_p.plot(rec, prec, lw=1.6, label=f"{BASELINE_DISPLAY.get(m, m)} (AP = {ap:.4f})")
        used.append(str(root / m / f"seed_{seed:02d}" / "predictions.csv"))
    if not used:
        plt.close(fig_r), plt.close(fig_p)
        return
    ax_r.plot([0, 1], [0, 1], ls=":", c="grey", lw=1)
    ax_r.set(xlabel="False positive rate", ylabel="True positive rate", title=f"ROC: attack vs normal (seed {seed})")
    ax_p.set(xlabel="Recall", ylabel="Precision", title=f"Precision-recall: attack vs normal (seed {seed})")
    for ax in (ax_r, ax_p):
        ax.legend(fontsize=8, loc="lower right" if ax is ax_r else "lower left")
        ax.grid(alpha=0.3)
    fig_r.tight_layout(), fig_p.tight_layout()
    fig_r.savefig(out / "roc.png", dpi=DPI), fig_p.savefig(out / "pr.png", dpi=DPI)
    plt.close(fig_r), plt.close(fig_p)
    note = "binary attack score 1 − p(Normal), every threshold of the saved test predictions"
    captions["roc.png"] = dict(sources=used, note=note)
    captions["pr.png"] = dict(sources=used, note=note)


def fig_confusion(root: Path, out: Path, seed: int, captions: Dict) -> None:
    df = _pred(root, "dtcatgard", seed)
    if df is None:
        return
    cm = np.zeros((N_CLASSES, N_CLASSES), dtype=int)
    np.add.at(cm, (df["y_true"].to_numpy(), df["y_pred"].to_numpy()), 1)
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    im = ax.imshow(cm, cmap="Blues")
    labels = [CLASS_DISPLAY[c] for c in CLASSES]
    ax.set_xticks(range(N_CLASSES), labels, rotation=30, ha="right", fontsize=8)
    ax.set_yticks(range(N_CLASSES), labels, fontsize=8)
    for i in range(N_CLASSES):
        for j in range(N_CLASSES):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=8,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set(xlabel="Predicted", ylabel="True", title=f"DT-CATGARD confusion matrix (test, seed {seed})")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(out / "confusion.png", dpi=DPI)
    plt.close(fig)
    captions["confusion.png"] = dict(sources=[str(root / "dtcatgard" / f"seed_{seed:02d}" / "predictions.csv")],
                                     note="counts of test windows; rows sum to the class supports")


def fig_calibration(root: Path, out: Path, seed: int, captions: Dict, bins: int = 15) -> None:
    df = _pred(root, "dtcatgard", seed)
    if df is None or "p_raw_0" not in df:
        return
    y = df["y_true"].to_numpy()
    fig, ax = plt.subplots(figsize=(5.6, 5.0))
    for prefix, label in (("p_raw_", "before (T = 1)"), ("p_", "after temperature scaling")):
        p = df[[f"{prefix}{k}" for k in range(N_CLASSES)]].to_numpy()
        conf, pred = p.max(1), p.argmax(1)
        edges = np.linspace(0, 1, bins + 1)
        xs, ys = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (conf > lo) & (conf <= hi)
            if m.sum() >= 20:
                xs.append(conf[m].mean())
                ys.append((pred[m] == y[m]).mean())
        ax.plot(xs, ys, marker="o", lw=1.4, label=label)
    ax.plot([0, 1], [0, 1], ls=":", c="grey")
    ax.set(xlabel="Confidence", ylabel="Accuracy", title=f"Reliability diagram (test, seed {seed})")
    ax.legend(fontsize=8), ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "calibration.png", dpi=DPI)
    plt.close(fig)
    captions["calibration.png"] = dict(sources=[str(root / "dtcatgard" / f"seed_{seed:02d}" / "predictions.csv")],
                                       note=f"{bins} confidence bins; bins with < 20 windows omitted")


def _metric(runs_dir: Path, model: str, path: str) -> List[float]:
    vals = []
    for p in sorted((runs_dir / model).glob("seed_*/metrics.json")):
        cur = json.loads(p.read_text())
        for k in path.split("."):
            cur = cur.get(k) if isinstance(cur, dict) else None
        if cur is not None:
            vals.append(float(cur))
    return vals


def fig_ablation(root: Path, out: Path, captions: Dict) -> None:
    steps = [("ablation_A_traffic_temporal", "A: traffic only"), ("ablation_B_plus_twin", "B: + twin state"),
             ("ablation_C_plus_graph", "C: + graph"), ("dtcatgard", "D: + attention")]
    names, means, los, his, ns = [], [], [], [], []
    for m, label in steps:
        v = _metric(root, m, "argmax.macro_f1")
        if not v:
            continue
        ci = bootstrap_ci([x * 100 for x in v])
        names.append(label), means.append(ci["mean"]), los.append(ci["mean"] - ci["lo"]), his.append(ci["hi"] - ci["mean"])
        ns.append(ci["n"])
    if len(names) < 2:
        return
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.bar(range(len(names)), means, yerr=[los, his], capsize=4, color="#4C72B0")
    for i, (mval, n) in enumerate(zip(means, ns)):
        ax.text(i, mval, f"{mval:.2f}\n(n={n})", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(len(names)), names, fontsize=8)
    ax.set(ylabel="Macro-F1, %", title="Ablation (test)")
    lo = min(means) - 5
    ax.set_ylim(max(0, lo), 100)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "ablation.png", dpi=DPI)
    plt.close(fig)
    captions["ablation.png"] = dict(sources=[str(root / m / "seed_*/metrics.json") for m, _ in steps],
                                    note="mean over seeds, error bars = 95 % bootstrap interval")


def fig_latency(res: Path, out: Path, captions: Dict) -> None:
    p = res / "latency.json"
    if not p.exists():
        return
    d = json.loads(p.read_text())
    rows = d["rows"]
    s = [r["n_switches"] for r in rows]
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.plot(s, [r["total"]["mean_ms"] for r in rows], marker="o", label="total (mean)")
    ax.plot(s, [r["total"]["p95_ms"] for r in rows], marker="s", ls="--", label="total (p95)")
    ax.plot(s, [r["model"]["mean_ms"] for r in rows], marker="^", ls=":", label="model (mean)")
    ax.set(xlabel="Switches (hosts 50/150/300/600)", ylabel="ms", title=f"Decision-step latency ({d.get('device')})")
    ax.set_xticks(s)
    ax.legend(fontsize=8), ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "latency.png", dpi=DPI)
    plt.close(fig)
    captions["latency.png"] = dict(sources=[str(p)], note=d.get("note", ""))


def fig_training(root: Path, out: Path, captions: Dict) -> None:
    recs = sorted((root / "dtcatgard").glob("seed_*/record.json"))
    if not recs:
        return
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 3.6))
    for p in recs:
        h = json.loads(p.read_text())["history"]
        e = [x["epoch"] for x in h]
        a1.plot(e, [x["loss"] for x in h], lw=1.2, label=p.parent.name)
        a2.plot(e, [x["val_macro_f1"] for x in h], lw=1.2, label=p.parent.name)
    a1.set(xlabel="Epoch", ylabel="Training loss", title="Loss (2.7) + (2.8)")
    a2.set(xlabel="Epoch", ylabel="Validation macro-F1", title="Model selection")
    for a in (a1, a2):
        a.grid(alpha=0.3), a.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "training.png", dpi=DPI)
    plt.close(fig)
    captions["training.png"] = dict(sources=[str(p) for p in recs], note="history saved during training")


def fig_response(res: Path, out: Path, captions: Dict) -> None:
    p = res / "response_logs.json"
    if not p.exists():
        return
    logs = json.loads(p.read_text())
    hv = [np.asarray(l["hv_history"], dtype=float) for l in logs if l.get("hv_history")]
    if hv:
        g = min(len(h) for h in hv)
        arr = np.stack([h[:g] for h in hv])
        mean = arr.mean(0)
        lo, hi = [], []
        for k in range(g):
            ci = bootstrap_ci(arr[:, k], n_boot=2000)
            lo.append(ci["lo"]), hi.append(ci["hi"])
        gens = np.arange(0, g)          # 0 = initial random population
        fig, ax = plt.subplots(figsize=(7.0, 4.0))
        ax.plot(gens, mean, marker="o", ms=3, label=f"mean over {len(hv)} runs (contexts × seeds)")
        ax.fill_between(gens, lo, hi, alpha=0.25, label="95 % bootstrap interval")
        ax.set(xlabel="Generation (0 = initial population)", ylabel="Hypervolume (normalised objectives)",
               title="NSGA-II convergence")
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        ax.legend(fontsize=8), ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(out / "convergence.png", dpi=DPI)
        plt.close(fig)
        captions["convergence.png"] = dict(sources=[str(p)], note="hypervolume logged by NSGA-II at every generation")
    ex = next((l for l in logs if l.get("pareto")), None)
    if ex:
        pts = np.asarray(ex["pareto"], dtype=float)  # rows: f1 residual risk, f2 latency, f3 TCAM, f4 −throughput
        fig = plt.figure(figsize=(6.4, 5.0))
        ax = fig.add_subplot(111, projection="3d")
        ax.scatter(pts[:, 0], pts[:, 1], 100 * pts[:, 2], s=18, alpha=0.8, label="feasible Pareto set")
        k = ex.get("knee")
        if k is not None:
            ax.scatter([k[0]], [k[1]], [100 * k[2]], s=80, c="red", marker="*", label="knee point (2.17)")
        ax.set_xlabel("f1 residual risk")
        ax.set_ylabel("f2 latency, ms")
        ax.set_zlabel("f3 TCAM, %")
        ax.set_title(f"Pareto set ({ex.get('attack_class', '')}, context {ex.get('context_id', '')})")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "pareto.png", dpi=DPI)
        plt.close(fig)
        captions["pareto.png"] = dict(sources=[str(p)], note="final feasible non-dominated set of one context; "
                                                             "the knee is one of the plotted points")


def draw_all(cfg: Config, log: Callable[[str], None] = print, seed: int = 0) -> None:
    root = Path(cfg.paths.runs_dir) / cfg.data.dataset
    res = Path(cfg.paths.results_dir) / cfg.data.dataset
    out = res / "figures"
    out.mkdir(parents=True, exist_ok=True)
    captions: Dict = {}
    models = ["random_forest", "cnn1d", "lstm", "cnn_lstm", "attention_lstm", "dtcatgard"]
    fig_roc_pr(root, out, models, seed, captions)
    fig_confusion(root, out, seed, captions)
    fig_calibration(root, out, seed, captions)
    fig_ablation(root, out, captions)
    fig_latency(res, out, captions)
    fig_training(root, out, captions)
    fig_response(res, out, captions)
    (out / "captions.json").write_text(json.dumps(captions, indent=2, ensure_ascii=False))
    log(f"figures: {sorted(captions)} -> {out}")
