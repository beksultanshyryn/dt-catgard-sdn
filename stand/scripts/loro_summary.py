"""Summary of a leave-one-run-out evaluation (stand/scripts/loro.sh): every fold (test run) and the
mean over the folds with a 95 % t-interval, from the saved metrics of every model and seed.

    python stand/scripts/loro_summary.py --dataset stand_s2_full

Reads runs/loro/<data set>/run_<k>/<data set>/<model>/seed_*/metrics.json and .../common/split.json;
writes results/loro/<data set>/summary.md.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import sys

NAMES = {"random_forest": "Random Forest", "cnn1d": "1D-CNN", "lstm": "LSTM", "cnn_lstm": "CNN-LSTM",
         "attention_lstm": "Attention-LSTM", "dtcatgard": "DT-CATGARD"}
ORDER = ["random_forest", "cnn1d", "lstm", "cnn_lstm", "attention_lstm", "dtcatgard"]
CLASS_SHORT = ("норма", "DDoS", "FTS", "CPF", "PV")      # order of schema.CLASSES
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
        11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 20: 2.086, 30: 2.042}


def t975(df: int) -> float:
    if df in T975:
        return T975[df]
    keys = sorted(T975)
    return T975[max(k for k in keys if k <= df)] if df > 0 else float("nan")


def mean_ci(xs):
    xs = [x for x in xs if x is not None and not math.isnan(x)]
    if not xs:
        return None, None
    m = sum(xs) / len(xs)
    if len(xs) < 2:
        return m, None
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))
    return m, t975(len(xs) - 1) * sd / math.sqrt(len(xs))


def fmt(m, h, scale=100.0, nd=1):
    if m is None:
        return "—"
    s = f"{m * scale:.{nd}f}"
    return s if h is None else f"{s} ± {h * scale:.{nd}f}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--root", default="runs/loro")
    ap.add_argument("--out", default="results/loro")
    args = ap.parse_args(argv)
    base = os.path.join(args.root, args.dataset)
    folds = sorted((int(m.group(1)), p) for p in glob.glob(os.path.join(base, "run_*"))
                   if (m := re.search(r"run_(\d+)$", p)))
    if not folds:
        print(f"no folds under {base}", file=sys.stderr)
        return 1
    per = {}            # model -> fold -> dict of metric -> mean over seeds
    info = {}           # fold -> (test run dir, test class counts, n test windows, seeds)
    models = set()
    for k, path in folds:
        root = os.path.join(path, args.dataset)
        try:
            sp = json.load(open(os.path.join(root, "common", "split.json")))
            info[k] = (os.path.basename(str(sp.get("test_run_dir") or f"run {k}")), sp.get("class_counts", {}).get("test"),
                       sp.get("n_test"))
        except OSError:
            info[k] = (f"run {k}", None, None)
        for mdir in glob.glob(os.path.join(root, "*")):
            name = os.path.basename(mdir)
            if name == "common":
                continue
            vals = {}
            for mf in glob.glob(os.path.join(mdir, "seed_*", "metrics.json")):
                a = json.load(open(mf)).get("argmax", {})
                for key in ("accuracy", "macro_f1", "fpr", "roc_auc"):
                    if a.get(key) is not None:
                        vals.setdefault(key, []).append(float(a[key]))
            if vals:
                models.add(name)
                per.setdefault(name, {})[k] = {key: sum(v) / len(v) for key, v in vals.items()} | {
                    "seeds": len(vals.get("macro_f1", []))}
    order = [m for m in ORDER if m in models] + sorted(m for m in models if m not in ORDER)
    lines = [f"# Leave-one-run-out: {args.dataset}", "",
             "Каждый прогон по очереди — тестовая часть; модели обучены на остальных (последние 12,5 % их "
             "тактов по времени — валидация). Значения на тесте, argmax; в каждой клетке — среднее по seed "
             "фолда. Итог — среднее по фолдам ± полуширина 95 % t-интервала (по фолдам).", "",
             "## Фолды", "", "| Фолд | Тестовый прогон | Окон в тесте | Окна теста по классам |", "|---|---|---|---|"]
    for k, _ in folds:
        run, counts, n = info[k]
        if isinstance(counts, list):
            counts = ", ".join(f"{c} {v}" for c, v in zip(CLASS_SHORT, counts))
        lines.append(f"| {k} | {run} | {n if n is not None else '—'} | {counts if counts is not None else '—'} |")
    lines += ["", "## Итог по фолдам, %", "",
              "| Модель | Фолдов | Accuracy | Macro-F1 | FPR | ROC-AUC |", "|---|---|---|---|---|---|"]
    for m in order:
        f = per[m]
        row = [NAMES.get(m, m), str(len(f))]
        for key, scale, nd in (("accuracy", 100, 1), ("macro_f1", 100, 1), ("fpr", 100, 1), ("roc_auc", 1, 3)):
            mm, hh = mean_ci([f[k].get(key) for k in f])
            row.append(fmt(mm, hh, scale, nd))
        lines.append("| " + " | ".join(row) + " |")
    lines += ["", "## Macro-F1 по фолдам, %", "",
              "| Модель | " + " | ".join(f"фолд {k} ({info[k][0]})" for k, _ in folds) + " |",
              "|---|" + "---|" * len(folds)]
    for m in order:
        cells = [(f"{per[m][k]['macro_f1'] * 100:.1f}" if k in per[m] and "macro_f1" in per[m][k] else "—")
                 for k, _ in folds]
        lines.append(f"| {NAMES.get(m, m)} | " + " | ".join(cells) + " |")
    out_dir = os.path.join(args.out, args.dataset)
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "summary.md")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nsaved {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
