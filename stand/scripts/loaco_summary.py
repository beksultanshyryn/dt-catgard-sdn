"""Summary of leave-one-attack-class-out (stand/scripts/loaco.sh): for every left-out attack family, how
the model trained without it treats its test windows, next to the full model trained on every class.

    python stand/scripts/loaco_summary.py --dataset stand_s2_all [--root runs/loaco] [--full runs/stand_s2_all]

Reads <root>/<class>/<data set>/dtcatgard/seed_*/predictions.csv (+ common/split.json) and the full
model's <full>/dtcatgard/seed_*/predictions.csv; writes --out (Markdown) and prints it.

Per left-out family (test windows whose last tick is of that class):
  forecast recall   share of the windows whose forecast residual is above ε, the threshold of that
                    model (eps_percentile of the residuals of the clean normal validation windows):
                    the anomaly branch, the one that can catch a family it was not trained on;
  classifier        shares of the windows the classifier calls normal / another attack class;
  class or ε        share detected by either (classifier says "attack" or the residual is above ε);
  ε on normal       share of the clean normal test windows above ε (false alarms of the branch);
  macro-F1 rest     macro-F1 of the classifier over the other four classes (test windows of the
                    left-out family removed): does the model still work on what it was trained on.
Mean over the seeds, [min; max] over the seeds in brackets.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
if os.path.join(REPO, "src") not in sys.path:
    sys.path.insert(0, os.path.join(REPO, "src"))
from dt_catgard.experiments.heldout import fmt_rate, summarize  # noqa: E402
from dt_catgard.schema import CLASSES, VARIANTS  # noqa: E402

SHORT = {"DDoS": "DDoS", "FlowTableSaturation": "переполнение таблиц", "ControlPlaneFlood": "флуд плоскости управления",
         "PolicyViolation": "нарушение политики", "Normal": "норма"}


def seeds(model_dir: str):
    return sorted(glob.glob(os.path.join(model_dir, "seed_*", "predictions.csv")))


def stats(df: pd.DataFrame, k: int) -> dict:
    m = (df["y_true"] == k).to_numpy()
    if not m.any():
        return {}
    an = df["anomaly"].to_numpy().astype(bool) if "anomaly" in df else np.zeros(len(df), bool)
    yp = df["y_pred"].to_numpy()
    yt = df["y_true"].to_numpy()
    clean = df["clean_normal"].to_numpy().astype(bool) if "clean_normal" in df else (yt == 0)
    rest = ~m
    labels = [c for c in range(len(CLASSES)) if c != k]
    return dict(n=int(m.sum()), fc=float(an[m].mean()), cls_normal=float((yp[m] == 0).mean()),
                cls_other=float(((yp[m] != 0) & (yp[m] != k)).mean()), cls_same=float((yp[m] == k).mean()),
                either=float(((yp[m] != 0) | an[m]).mean()),
                eps_fpr=float(an[clean].mean()) if clean.any() else float("nan"),
                f1_rest=float(f1_score(yt[rest], yp[rest], labels=labels, average="macro", zero_division=0)))


def agg(rows, key, scale=100.0):
    v = np.array([r[key] for r in rows if r and np.isfinite(r[key])], dtype=float)
    if not len(v):
        return "—"
    if len(v) == 1:
        return f"{v[0] * scale:.1f}"
    return f"{v.mean() * scale:.1f} [{v.min() * scale:.1f}; {v.max() * scale:.1f}]"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--root", default="runs/loaco")
    ap.add_argument("--full", default=None, help="runs directory of the full model [runs/<data set>]")
    ap.add_argument("--classes", nargs="*", default=list(CLASSES[1:]))
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    full_dir = os.path.join(args.full or os.path.join("runs", args.dataset), "dtcatgard")
    full = [pd.read_csv(p) for p in seeds(full_dir)]
    lines = [f"# Leave-one-attack-class-out: {args.dataset}", ""]
    lines.append("Каждое семейство атак по очереди исключено из обучения и валидации обеих ветвей и кодировщика: "
                 "убраны все окна, в чьих тактах (вход и цель прогноза) есть такт этого класса. Тест — полная тестовая "
                 "часть разбиения по времени. ε — порог прогностической ветви той же модели (перцентиль остатков "
                 "чистых нормальных окон валидации). Среднее по seed, в скобках [мин; макс] по seed.")
    lines.append("")
    hdr = ("| Исключено | окон в тесте | полнота прогностической ветви при ε | то же у полной модели | "
           "классификатор: «норма» | классификатор: другая атака | класс или ε | ε: доля чистых нормальных окон выше | "
           "macro-F1 по остальным 4 классам |")
    lines += [hdr, "|---|---|---|---|---|---|---|---|---|"]
    notes = []
    for c in args.classes:
        k = CLASSES.index(c)
        mdir = os.path.join(args.root, c, args.dataset, "dtcatgard")
        files = seeds(mdir)
        rows = [stats(pd.read_csv(p), k) for p in files]
        frows = [stats(df, k) for df in full]
        sp_path = os.path.join(args.root, c, args.dataset, "common", "split.json")
        if os.path.exists(sp_path):
            sp = json.load(open(sp_path))
            if sp.get("exclude_classes") != [c]:
                notes.append(f"{c}: split.json говорит exclude_classes = {sp.get('exclude_classes')}")
            cc = (sp.get("class_counts") or {})
            if cc.get("train") and cc["train"][k] != 0:
                notes.append(f"{c}: в обучении {cc['train'][k]} окон этого класса — исключение не сработало")
        if not rows:
            lines.append(f"| {SHORT.get(c, c)} | нет моделей в {mdir} | | | | | | | |")
            continue
        n = rows[0].get("n", 0) if rows[0] else 0
        lines.append("| %s (%d seed) | %d | %s | %s | %s | %s | %s | %s | %s |" % (
            SHORT.get(c, c), len(rows), n, agg(rows, "fc"), agg(frows, "fc") if frows else "—",
            agg(rows, "cls_normal"), agg(rows, "cls_other"), agg(rows, "either"), agg(rows, "eps_fpr"),
            agg(rows, "f1_rest")))
    lines.append("")
    lines.append(f"Полная модель: {full_dir} ({len(full)} seed). Классификатор не может назвать класс, которого не видел: "
                 "окна исключённого семейства он относит к норме или к другой атаке; поймать их как отклонение может "
                 "прогностическая ветвь.")
    lines += ["", "## Все эпизоды исключённого семейства в серии", "",
              "Модель, обученная без семейства, не видела ни одного его окна ни в обучении, ни в валидации, поэтому её "
              "можно проверить на всех эпизодах семейства в серии, а не только в тестовой части "
              "(heldout_predictions.csv). Доли — по всем окнам эпизодов (число окон эпизода за seed усреднено), в "
              "скобках 95 % бутстреп-интервал по эпизодам; ниже — по видам семейства.", "",
              "| Исключено | вид | эпизодов | окон | seed | обнаружено (класс или ε) | выше ε | "
              "эпизодов, где обнаружена хотя бы половина окон |", "|---|---|---|---|---|---|---|---|"]
    for c in args.classes:
        k = CLASSES.index(c)
        files = sorted(glob.glob(os.path.join(args.root, c, args.dataset, "dtcatgard", "seed_*",
                                              "heldout_predictions.csv")))
        frames = [pd.read_csv(f) for f in files]
        r = summarize(frames, k) if frames else None
        if not r:
            lines.append(f"| {SHORT.get(c, c)} | все | нет heldout_predictions.csv | | | | | |")
            continue
        lines.append("| %s | все | %d | %d | %d | %s | %s | %.0f %% |" % (
            SHORT.get(c, c), r["episodes"], r["windows"], r["seeds"], fmt_rate(r["detected"]),
            fmt_rate(r["flag_rate"]), 100 * r["episodes_half_detected"]))
        if "variant" in frames[0]:
            for vi in sorted(set(frames[0].loc[frames[0]["y_true"] == k, "variant"].astype(int))):
                rv = summarize(frames, k, vi)
                if rv:
                    lines.append("| | %s | %d | %d | %d | %s | %s | %.0f %% |" % (
                        VARIANTS[vi].split(":", 1)[-1], rv["episodes"], rv["windows"], rv["seeds"],
                        fmt_rate(rv["detected"]), fmt_rate(rv["flag_rate"]), 100 * rv["episodes_half_detected"]))
    if notes:
        lines += ["", "**Проверка:** " + "; ".join(notes)]
    text = "\n".join(lines) + "\n"
    print(text)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
