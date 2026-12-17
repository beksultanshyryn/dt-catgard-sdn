"""Search budget curves of the article (docs/article_log.md, 31.10 17:00; Dodge et al., EMNLP 2019 "Show your work"),
descriptive, from the search summaries (validation only; D-fresh is not read).

For each searched baseline (runs/article/stand_v2_fig3_1/search/<model>_<inputs>/summary.json, N configurations):
- expected maximum validation macro-F1 of n random configurations, n = 1..N (Dodge et al., draws with replacement):
  E[max] = sum_i v_(i) * ((i/N)^n - ((i-1)/N)^n), v sorted ascending;
- expected validation macro-F1 of the configuration the declared key would pick among n configurations drawn without
  replacement (article.search.val_key: first FPR <= the limit, then macro-F1, else the smallest FPR), by Monte Carlo
  (20 000 draws, numpy seed 0), and how often that pick is the configuration selected by the full search.

    python scripts/article_budget_curves.py [--root runs/article/stand_v2_fig3_1/search] [--out results/article]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

STEPS = (1, 2, 3, 5, 10, 15, 20)


def dodge(v: np.ndarray) -> np.ndarray:
    v = np.sort(v)
    N = len(v)
    i = np.arange(1, N + 1)
    return np.array([float(np.sum(v * ((i / N) ** n - ((i - 1) / N) ** n))) for n in range(1, N + 1)])


def by_key(rows: list, n_draws: int = 20000, seed: int = 0):
    N = len(rows)
    f1 = np.array([r["val_macro_f1"] for r in rows])
    keys = [tuple(r["key"]) for r in rows]
    sel = next((k for k, r in enumerate(rows) if r.get("selected")), None)
    rng = np.random.default_rng(seed)
    mean, same = [], []
    for n in range(1, N + 1):
        picks = []
        for _ in range(n_draws if n < N else 1):
            idx = rng.choice(N, size=n, replace=False)
            picks.append(max(idx, key=lambda k: keys[k]))
        picks = np.array(picks)
        mean.append(float(f1[picks].mean()))
        same.append(float(np.mean(picks == sel)) if sel is not None else None)
    return mean, same, sel


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/article/stand_v2_fig3_1/search")
    ap.add_argument("--out", default="results/article")
    a = ap.parse_args()
    res = {}
    for f in sorted(Path(a.root).glob("*/summary.json")):
        s = json.loads(f.read_text())
        rows = s["rows"]
        if len(rows) < 2:
            continue
        v = np.array([r["val_macro_f1"] for r in rows])
        mean, same, sel = by_key(rows)
        res[f.parent.name] = dict(model=s["model"], inputs=s["inputs"], n=len(rows), val_macro_f1=v.tolist(),
                                  meets_fpr=int(sum(r["meets_fpr"] for r in rows)),
                                  default_val_macro_f1=float(v[0]), selected=sel,
                                  selected_val_macro_f1=None if sel is None else float(v[sel]),
                                  expected_max=dodge(v).tolist(), expected_by_key=mean, share_same_pick=same)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "budget_curves.json").write_text(json.dumps(res, indent=1))
    L = ["# Кривые бюджета поиска (описательно, только валидация)", "",
         "Ожидаемый наибольший macro-F1 на валидации среди n случайных конфигураций (Dodge et al., 2019) и ожидаемый "
         "macro-F1 конфигурации, которую выбрал бы объявленный ключ (сначала FPR не выше предела, затем macro-F1) "
         "среди n конфигураций без повторов. Конфигурация 0 — по умолчанию (диссертация). «FPR ≤ предела» — сколько "
         "конфигураций дали FPR на валидации не выше `train.fpr_limit`; если ни одной, ключ выбирает наименьшую FPR.", "",
         "| Поиск | N | FPR ≤ предела | по умолчанию | выбрана | " + " | ".join(f"E max, n={n}" for n in STEPS) + " | "
         + " | ".join(f"по ключу, n={n}" for n in STEPS) + " |",
         "|---|---|---|---|---|" + "---|" * (2 * len(STEPS))]
    for name, r in res.items():
        em = [f"{r['expected_max'][n - 1]:.4f}" if n <= r["n"] else "—" for n in STEPS]
        ek = [f"{r['expected_by_key'][n - 1]:.4f}" if n <= r["n"] else "—" for n in STEPS]
        sv = "—" if r["selected_val_macro_f1"] is None else f"c{r['selected']:02d}: {r['selected_val_macro_f1']:.4f}"
        L.append(f"| {name} | {r['n']} | {r['meets_fpr']} | {r['default_val_macro_f1']:.4f} | {sv} | " + " | ".join(em) + " | "
                 + " | ".join(ek) + " |")
    (out / "budget_curves.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
