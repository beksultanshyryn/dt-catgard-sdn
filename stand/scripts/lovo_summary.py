"""Summary of leave-one-variant-out (stand/scripts/lovo.sh): for every left-out attack kind, how the model
trained without it treats its test windows, next to the full model trained on every kind.

    python stand/scripts/lovo_summary.py --dataset stand_v2_fig3_1 --variants DDoS:http_flood ... \
        [--root runs/lovo] [--full runs/stand_v2_fig3_1] [--out results/lovo/<data set>/summary.md]

Reads metrics.json of <root>/<Class_kind>/<data set>/dtcatgard/seed_* and of the full model
(<full>/dtcatgard/seed_*): by_variant (windows of the kind in the test part), forecast_branch. Per kind:
  as its family  share of its windows the classifier puts into the right class
  other attack   ... into another attack class;   normal: ... into the normal class
  ε              share above the threshold ε of the forecasting branch
  detected       share detected by either (class != normal or above ε)
  ε on normal    share of clean normal test windows above ε (false alarms of the branch)
Mean over the seeds, [min; max] in brackets.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
if os.path.join(REPO, "src") not in sys.path:
    sys.path.insert(0, os.path.join(REPO, "src"))
from dt_catgard.experiments.heldout import fmt_rate, summarize  # noqa: E402
from dt_catgard.schema import CLASSES, VARIANTS  # noqa: E402


def load(model_dir):
    return [json.load(open(p)) for p in sorted(glob.glob(os.path.join(model_dir, "seed_*", "metrics.json")))]


def row(runs, variant):
    cls = variant.split(":")[0]
    vals = {k: [] for k in ("n", "same", "other", "normal", "flag", "det", "eps_fpr")}
    for m in runs:
        bv = (m.get("by_variant") or {}).get(variant)
        if not bv:
            continue
        pr = bv["predicted"]
        vals["n"].append(bv["n"])
        vals["same"].append(pr.get(cls, 0.0))
        vals["normal"].append(pr.get("Normal", 0.0))
        vals["other"].append(sum(v for k, v in pr.items() if k not in (cls, "Normal")))
        vals["flag"].append(bv["flag_rate"])
        vals["det"].append(bv["detected"])
        vals["eps_fpr"].append((m.get("forecast_branch") or {}).get("fpr_clean_normal_test", float("nan")))
    return vals


def cell(v, pct=True):
    v = [x for x in v if x is not None and not np.isnan(x)]
    if not v:
        return "—"
    f = (lambda x: "%.1f" % (100 * x)) if pct else (lambda x: "%d" % x)
    if len(v) == 1 or min(v) == max(v):
        return f(v[0])
    return "%s [%s; %s]" % (f(float(np.mean(v))), f(min(v)), f(max(v)))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--variants", nargs="+", required=True)
    ap.add_argument("--root", default="runs/lovo")
    ap.add_argument("--full", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    full = load(os.path.join(args.full or os.path.join("runs", args.dataset), "dtcatgard"))
    L = ["# Leave-one-variant-out: незнакомый вид атаки знакомого семейства", "",
         "Набор `%s`. Каждый вид по очереди исключён из обучения и валидации (все окна, где есть его такт, во входе "
         "или в цели прогноза); его семейство обучается на остальных видах. Тест — полная тестовая часть; окна вида — "
         "по метке последнего такта. Среднее по seed, в скобках [мин; макс]; «полная» — модель, обученная на всех видах."
         % args.dataset, "",
         "| Вид (исключён) | окон | модель | как своё семейство | как другая атака | как норма | выше ε | обнаружено "
         "(класс или ε) | чистая норма выше ε |",
         "|---|---|---|---|---|---|---|---|---|"]
    for v in args.variants:
        runs = load(os.path.join(args.root, v.replace(":", "_"), args.dataset, "dtcatgard"))
        for label, rs in (("без вида", runs), ("полная", full)):
            r = row(rs, v)
            if not r["n"]:
                L.append("| %s | — | %s | нет окон или нет прогонов | | | | | |" % (v, label))
                continue
            L.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                v, cell(r["n"], pct=False), label, cell(r["same"]), cell(r["other"]), cell(r["normal"]),
                cell(r["flag"]), cell(r["det"]), cell(r["eps_fpr"])))
    L += ["", "## Все эпизоды вида в серии", "",
          "Модель, обученная без вида, не видела ни одного его окна ни в обучении, ни в валидации, поэтому её можно "
          "проверить на всех эпизодах вида в серии, а не только на эпизодах тестовой части (heldout_predictions.csv). "
          "Доли — по всем окнам эпизодов (число окон эпизода за seed усреднено), в скобках 95 % бутстреп-интервал по "
          "эпизодам. Ложные срабатывания на норме — в таблице выше (норма тестовой части).", "",
          "| Вид (исключён) | эпизодов | окон | seed | обнаружено (класс или ε) | выше ε | как своё семейство | "
          "эпизодов, где обнаружена хотя бы половина окон |",
          "|---|---|---|---|---|---|---|---|"]
    for v in args.variants:
        files = sorted(glob.glob(os.path.join(args.root, v.replace(":", "_"), args.dataset, "dtcatgard", "seed_*",
                                              "heldout_predictions.csv")))
        r = summarize([pd.read_csv(f) for f in files], CLASSES.index(v.split(":")[0]), VARIANTS.index(v)) \
            if files else None
        if not r:
            L.append("| %s | — | — | — | нет heldout_predictions.csv (обучено до 15.10 вечер?) | | | |" % v)
            continue
        L.append("| %s | %d | %d | %d | %s | %s | %s | %.0f %% |" % (
            v, r["episodes"], r["windows"], r["seeds"], fmt_rate(r["detected"]), fmt_rate(r["flag_rate"]),
            fmt_rate(r["as_own_class"]), 100 * r["episodes_half_detected"]))
    text = "\n".join(L) + "\n"
    print(text)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
