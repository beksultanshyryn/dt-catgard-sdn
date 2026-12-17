"""How much the evaluation protocol moves the numbers. A random forest built like the baseline of
table 3.1 (window statistics: mean, std, min, max and last tick; 200 trees; balanced class weights;
here without SMOTE) is trained on the windows of a stand data set four times:

  split by time   the protocol: training = the first part of the series, test = its last part
                  (for series 2 the whole last run, which the model has not seen);
  random split    the same windows shuffled 70/30. Neighbouring windows share 19 of their 20 ticks,
                  so almost every test window has a near-copy in the training part (leakage) --
                  the usual reason why intrusion detection papers report ~99 % on random splits;

each with the flow-only features of the baselines (groups Flow and Distribution, 11 of 25) and with
all 25 features. Nothing here is a result of DT-CATGARD; it shows what the protocol does to the
numbers. Run from the repository root with the venv active:

    python stand/scripts/split_check.py --config configs/stand_offline.yaml --set data.dataset=stand_s2_full

Writes results/<data set>/split_check.md.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
if os.path.join(REPO, "src") not in sys.path:
    sys.path.insert(0, os.path.join(REPO, "src"))

from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score  # noqa: E402

from dt_catgard.config import load_config  # noqa: E402
from dt_catgard.data.windows import iterate_batches  # noqa: E402
from dt_catgard.models.baselines import flow_only, window_stats  # noqa: E402
from dt_catgard.schema import N_EDGE_FEATURES, N_NODE_FEATURES, NORMAL  # noqa: E402
from dt_catgard.training.runner import prepare  # noqa: E402


def features(prep, ends: np.ndarray, which: str) -> np.ndarray:
    out = []
    for b in iterate_batches(prep.data, ends, 2048):
        if which == "flow":
            x = flow_only(b["node"], b["edge"])
        else:
            n, e = b["node"][..., :N_NODE_FEATURES], b["edge"][..., :N_EDGE_FEATURES]
            x = torch.cat([n.reshape(n.shape[0], n.shape[1], -1), e.reshape(e.shape[0], e.shape[1], -1)], -1)
        out.append(window_stats(x.numpy()))
    return np.concatenate(out)


def evaluate(xtr, ytr, xte, yte, seed: int, trees: int):
    clf = RandomForestClassifier(n_estimators=trees, class_weight="balanced", n_jobs=-1, random_state=seed,
                                 min_samples_leaf=2)
    clf.fit(xtr, ytr)
    p = clf.predict(xte)
    normal = yte == NORMAL
    return dict(acc=100 * accuracy_score(yte, p),
                f1=100 * f1_score(yte, p, average="macro", labels=list(range(5)), zero_division=0),
                fpr=100 * float((p[normal] != NORMAL).mean()) if normal.any() else float("nan"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default="configs/stand_offline.yaml")
    ap.add_argument("--set", nargs="*", default=[], help="config overrides key=value")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--trees", type=int, default=200)
    args = ap.parse_args(argv)
    overrides = {k: yaml.safe_load(v) for k, v in (kv.split("=", 1) for kv in args.set)}
    cfg = load_config(args.config, overrides)
    prep = prepare(cfg, log=lambda *_: None)
    sp = prep.split
    labels = prep.ds.labels
    rng = np.random.default_rng(args.seed)
    every = np.concatenate([sp.train, sp.val, sp.test])
    perm = rng.permutation(every)
    cut = int(0.7 * len(perm))
    splits = {"по времени (протокол)": (sp.train, sp.test), "случайное 70/30": (perm[:cut], perm[cut:])}
    rows = []
    for fname, which in (("признаки трафика (11 из 25)", "flow"), ("все 25 признаков", "all")):
        for sname, (tr, te) in splits.items():
            t0 = time.time()
            xtr, xte = features(prep, tr, which), features(prep, te, which)
            m = evaluate(xtr, labels[tr], xte, labels[te], args.seed, args.trees)
            rows.append((fname, sname, len(tr), len(te), m, time.time() - t0))
            print("%-28s %-22s train %6d test %6d  acc %5.1f  macro-F1 %5.1f  FPR %5.1f  [%.0f s]"
                  % (fname, sname, len(tr), len(te), m["acc"], m["f1"], m["fpr"], time.time() - t0), flush=True)
    out_dir = os.path.join(cfg.paths.results_dir, cfg.data.dataset)
    os.makedirs(out_dir, exist_ok=True)
    lines = ["# Случайный лес: разбиение по времени против случайного (%s)" % cfg.data.dataset, "",
             "Тот же набор окон, случайный лес как базовая модель табл. 3.1 (статистики окна, %d деревьев, "
             "веса классов; без SMOTE), seed %d. Случайное разбиение — для сравнения: соседние окна "
             "совпадают на 19 из 20 тактов, и почти у каждого тестового окна есть почти копия в обучении "
             "(утечка). Это не результат DT-CATGARD, а проверка протокола." % (args.trees, args.seed), "",
             "| Признаки | Разбиение | Обучение, окон | Тест, окон | Accuracy, % | Macro-F1, % | FPR, % |",
             "|---|---|---|---|---|---|---|"]
    for fname, sname, ntr, nte, m, _ in rows:
        lines.append("| %s | %s | %d | %d | %.1f | %.1f | %.1f |" % (fname, sname, ntr, nte, m["acc"], m["f1"], m["fpr"]))
    path = os.path.join(out_dir, "split_check.md")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("saved", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
