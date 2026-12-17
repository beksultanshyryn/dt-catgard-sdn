"""Best baseline of the article protocol (docs/article_log.md, 16:39, fixed before any result): the largest mean
validation macro-F1 over the 5 final seeds among all baselines on the twin inputs (deep, graph, random forest,
gradient boosting, rule tree). The autoencoder is not a candidate: it gives attack against normal only.

Validation macro-F1 = mean F1 over the 5 classes of the argmax decisions in val_predictions.csv of each final seed
(the epoch chosen on validation), F1 of a class without true and predicted windows = 0.

    python scripts/article_best_baseline.py [--root runs/article/stand_v2_fig3_1] [--out results/article]
exit 0 with the choice, 2 if a candidate is not complete yet (nothing is written then).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

CANDIDATES = ("cnn_lstm", "attention_lstm", "lstm", "cnn1d", "egraphsage", "stgcn", "random_forest", "hgb", "rule")
SEEDS = (0, 1, 2, 3, 4)


def val_f1(path: Path) -> float:
    v = pd.read_csv(path, usecols=["y_true", "y_pred"])
    return float(f1_score(v["y_true"], v["y_pred"], average="macro", labels=list(range(5)), zero_division=0))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/article/stand_v2_fig3_1")
    ap.add_argument("--out", default="results/article")
    a = ap.parse_args()
    root = Path(a.root)
    rows = {}
    for m in CANDIDATES:
        d = root / f"{m}_twin"
        files = [d / f"seed_{s:02d}" / "val_predictions.csv" for s in SEEDS]
        missing = [str(f) for f in files if not f.exists() or not (f.parent / "metrics.json").exists()]
        if missing:
            print(f"{m}: not complete ({len(missing)} of {len(SEEDS)} seeds missing)")
            return 2
        f1 = [val_f1(f) for f in files]
        rows[m] = dict(seeds=list(SEEDS), val_macro_f1=f1, mean=float(np.mean(f1)), sd=float(np.std(f1, ddof=1)))
    best = max(CANDIDATES, key=lambda m: rows[m]["mean"])
    res = dict(rule="docs/article_log.md 16:39: largest mean validation macro-F1 over 5 final seeds, twin inputs",
               chosen=best, chosen_at=time.strftime("%Y-%m-%d %H:%M:%S %z"), candidates=rows)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "best_baseline.json").write_text(json.dumps(res, indent=1))
    lines = ["# Лучшая база на входах двойника (статья, A2 и A3)", "",
             "Правило — `docs/article_log.md`, запись 16:39, принято до итогов: наибольший средний macro-F1 на валидации "
             "по 5 финальным seed. Тест здесь не используется.", "",
             "| База | macro-F1 на валидации по seed 0–4 | среднее | SD |", "|---|---|---|---|"]
    for m in sorted(CANDIDATES, key=lambda m: -rows[m]["mean"]):
        r = rows[m]
        mark = " **(выбрана)**" if m == best else ""
        lines.append(f"| {m}{mark} | {' / '.join(f'{x:.4f}' for x in r['val_macro_f1'])} | {r['mean']:.4f} | {r['sd']:.4f} |")
    (out / "best_baseline.md").write_text("\n".join(lines) + "\n")
    print(best)
    return 0


if __name__ == "__main__":
    sys.exit(main())
