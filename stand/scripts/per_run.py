"""Results per test run: for a hold-out (stand/scripts/holdout.sh) or any evaluation whose test part
spans several runs, accuracy, macro-F1 and FPR of every model on the windows of each test run (mean
over the seeds), next to what the run was like: the share of ticks without telemetry after the offline
replay and the number of simultaneously active background flows (λ × mean flow duration, from the
scenario log). Run from the repository root with the venv active:

    python stand/scripts/per_run.py --root runs/holdout --dataset stand_s2_26 --out results/holdout/stand_s2_26/per_run.md

Reads <root>/<data set>/<model>/seed_*/predictions.csv and the run list of data/<data set>/meta.json;
per run <run>/check_stand_offline_replay.json (--check-name) and <run>/scenario.jsonl. Macro-F1 of a run
averages over the classes present in its test windows.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

NAMES = {"random_forest": "RF", "cnn1d": "1D-CNN", "lstm": "LSTM", "cnn_lstm": "CNN-LSTM",
         "attention_lstm": "Att-LSTM", "dtcatgard": "DT-CATGARD"}
ORDER = ["random_forest", "cnn1d", "lstm", "cnn_lstm", "attention_lstm", "dtcatgard"]


def per_run_metrics(df: pd.DataFrame) -> dict:
    out = {}
    for run, g in df.groupby("run"):
        yt, yp = g["y_true"].to_numpy(), g["y_pred"].to_numpy()
        labels = sorted(set(yt.tolist()))
        normal = yt == 0
        out[int(run)] = dict(n=len(g), acc=float((yt == yp).mean()),
                             f1=float(f1_score(yt, yp, labels=labels, average="macro", zero_division=0)),
                             fpr=float((yp[normal] != 0).mean()) if normal.any() else float("nan"))
    return out


def run_facts(run_dir: str, check_name: str) -> dict:
    f = {"missing": float("nan"), "active": float("nan"), "lam": float("nan"), "dur": float("nan")}
    p = os.path.join(run_dir, check_name)
    if os.path.exists(p):
        with open(p) as fh:
            f["missing"] = float((json.load(fh).get("twin") or {}).get("missing_share", float("nan")))
    sc = os.path.join(run_dir, "scenario.jsonl")
    if os.path.exists(sc):
        with open(sc) as fh:
            for line in fh:
                e = json.loads(line)
                if e.get("event") == "run_start":
                    lam, dur = e.get("flows_per_s"), e.get("mean_flow_duration_s")
                    if lam is not None and dur is not None:
                        f.update(lam=float(lam), dur=float(dur), active=float(lam) * float(dur))
                    break
    return f


def _rank(x):
    order = np.argsort(x)
    r = np.empty(len(x))
    r[order] = np.arange(len(x))
    return r


def corr(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 4 or np.std(a[ok]) == 0 or np.std(b[ok]) == 0:
        return None, None
    return float(np.corrcoef(a[ok], b[ok])[0, 1]), float(np.corrcoef(_rank(a[ok]), _rank(b[ok]))[0, 1])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default="runs/holdout")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--data", default="data", help="directory of the data sets")
    ap.add_argument("--check-name", default="check_stand_offline_replay.json")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    meta_p = os.path.join(args.data, args.dataset, "meta.json")
    run_dirs = (json.load(open(meta_p)).get("run_dirs") or []) if os.path.exists(meta_p) else []
    base = os.path.join(args.root, args.dataset)
    models = [m for m in ORDER if glob.glob(os.path.join(base, m, "seed_*", "predictions.csv"))]
    if not models:
        print("no predictions under", base)
        return 1
    res = {}
    for m in models:
        per_seed = [per_run_metrics(pd.read_csv(p)) for p in sorted(glob.glob(os.path.join(base, m, "seed_*", "predictions.csv")))]
        runs = sorted(set().union(*per_seed))
        res[m] = {r: {k: float(np.nanmean([s[r][k] for s in per_seed if r in s])) for k in ("acc", "f1", "fpr", "n")}
                  for r in runs}
    runs = sorted(set().union(*(res[m].keys() for m in models)))
    names = {r: (os.path.basename(str(run_dirs[r]).rstrip("/")) if r < len(run_dirs) and run_dirs[r] else str(r)) for r in runs}
    facts = {r: (run_facts(str(run_dirs[r]), args.check_name) if r < len(run_dirs) and run_dirs[r] else run_facts("", ""))
             for r in runs}
    lines = [f"# Результаты по тестовым прогонам: {args.dataset} ({args.root})", ""]
    lines.append("Macro-F1 (по классам, которые есть в окнах прогона), %, среднее по seed; рядом — доля тактов без "
                 "телеметрии после офлайн-пересчёта и число одновременно активных потоков фона (λ × средняя длительность).")
    lines.append("")
    lines.append("| Прогон | окон | без телеметрии, % | активных потоков | " + " | ".join(NAMES[m] for m in models) +
                 " | DT-CATGARD: accuracy / FPR, % |")
    lines.append("|---|---|---|---|" + "---|" * len(models) + "---|")
    for r in runs:
        f = facts[r]
        dt = res.get("dtcatgard", {}).get(r)
        lines.append("| %s | %d | %s | %s | %s | %s |" % (
            names[r], int(res[models[-1]].get(r, {}).get("n", 0)),
            "—" if math.isnan(f["missing"]) else "%.1f" % (100 * f["missing"]),
            "—" if math.isnan(f["active"]) else "%.0f" % f["active"],
            " | ".join("%.1f" % (100 * res[m][r]["f1"]) if r in res[m] else "—" for m in models),
            "—" if dt is None else "%.1f / %.1f" % (100 * dt["acc"], 100 * dt["fpr"])))
    lines.append("")
    if "dtcatgard" in res:
        f1 = [res["dtcatgard"].get(r, {}).get("f1", float("nan")) for r in runs]
        for label, key in (("доля тактов без телеметрии", "missing"), ("число активных потоков", "active")):
            p, s = corr(f1, [facts[r][key] for r in runs])
            if p is not None:
                lines.append(f"Связь macro-F1 DT-CATGARD по прогонам с параметром «{label}»: Пирсон {p:.2f}, Спирмен {s:.2f} "
                             f"({len(runs)} прогонов).")
        best = [m for m in models if m != "dtcatgard"]
        if best:
            gaps = []
            for r in runs:
                b = max((res[m][r]["f1"] for m in best if r in res[m]), default=float("nan"))
                gaps.append(res["dtcatgard"].get(r, {}).get("f1", float("nan")) - b)
            g = np.array(gaps, float)
            g = g[np.isfinite(g)]
            if len(g):
                lines.append(f"DT-CATGARD выше лучшей базовой модели прогона в {int((g > 0).sum())} из {len(g)} прогонов; "
                             f"разница от {100 * g.min():.1f} до {100 * g.max():.1f} п.п., в среднем {100 * g.mean():.1f}.")
    text = "\n".join(lines) + "\n"
    print(text)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
