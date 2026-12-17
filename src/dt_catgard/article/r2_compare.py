"""R2 of the article protocol: Greedy with the admissibility constraints of NSGA-II (greedy_c) against the knee of
NSGA-II on the 303 recorded contexts of v2 (definition in docs/article_log.md, written before the computation).

Per context: the share of legitimate traffic kept (true_legit_mbps / true_legit_none_mbps, %) and the residual risk
(true_residual_risk_pct); the knee's value is the mean over its 30 seeds. d = knee - greedy_c, paired by context; the 90 %
interval of the mean d by a cluster bootstrap over the 36 runs (all contexts of a drawn run; 10 000 replicates, seed 0;
docs/article_log.md 31.10 23:18, declared before the results: the contexts of one run share its background); the
bootstrap over contexts of 16:47 is reported alongside. Equivalent (TOST, alpha 0.05) when both cluster intervals lie
inside [-1, +1] percentage points. The old Greedy (physical constraints only) is shown alongside.

    python -m dt_catgard.article.r2_compare [--old results/stand_v2_fig3_1/response_stand] [--new results/article/r2_response_stand]
"""
from __future__ import annotations

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

MARGIN = 1.0


def load(path: Path):
    f = path / "rows_compact.jsonl.gz"
    if not f.exists():
        f = path / "rows.jsonl.gz"
    return [json.loads(l) for l in gzip.open(f, "rt")]


def per_context(rows, method):
    acc = defaultdict(list)
    for r in rows:
        if r["method"] != method:
            continue
        keep = 100.0 * r["true_legit_mbps"] / r["true_legit_none_mbps"] if r["true_legit_none_mbps"] else np.nan
        acc[(r["run"], r["episode"])].append((keep, r["true_residual_risk_pct"], bool(r["feasible"])))
    return {k: (float(np.nanmean([v[0] for v in vs])), float(np.mean([v[1] for v in vs])),
                float(np.mean([v[2] for v in vs]))) for k, vs in acc.items()}


def boot_ci(d: np.ndarray, level: float = 0.90, n: int = 10000, seed: int = 0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n, len(d)))
    m = d[idx].mean(axis=1)
    a = (1 - level) / 2
    return float(np.percentile(m, 100 * a)), float(np.percentile(m, 100 * (1 - a)))


def cluster_ci(d: np.ndarray, groups: list, level: float = 0.90, n: int = 10000, seed: int = 0):
    """Percentile interval of the mean of d, resampling whole groups (runs) with replacement."""
    rng = np.random.default_rng(seed)
    names = sorted(set(groups))
    idx = {g: np.array([i for i, x in enumerate(groups) if x == g]) for g in names}
    sums = np.array([d[idx[g]].sum() for g in names])
    cnts = np.array([len(idx[g]) for g in names])
    pick = rng.integers(0, len(names), size=(n, len(names)))
    m = sums[pick].sum(axis=1) / cnts[pick].sum(axis=1)
    a = (1 - level) / 2
    return float(np.percentile(m, 100 * a)), float(np.percentile(m, 100 * (1 - a)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", default="results/stand_v2_fig3_1/response_stand")
    ap.add_argument("--new", default="results/article/r2_response_stand")
    ap.add_argument("--out", default="results/article")
    a = ap.parse_args()
    old, new = load(Path(a.old)), load(Path(a.new))
    knee = per_context(old, "nsga2")
    g_old = per_context(old, "greedy")
    g_c = per_context(new, "greedy_c")
    keys = sorted(set(knee) & set(g_c) & set(g_old))
    res = dict(contexts=len(keys), margin_pp=MARGIN)
    for name, j in (("legit_kept_pct", 0), ("residual_risk_pct", 1)):
        k = np.array([knee[x][j] for x in keys])
        c = np.array([g_c[x][j] for x in keys])
        o = np.array([g_old[x][j] for x in keys])
        d = k - c
        lo, hi = cluster_ci(d, [x[0] for x in keys])
        clo, chi = boot_ci(d)
        res[name] = dict(knee_mean=float(k.mean()), greedy_c_mean=float(c.mean()), greedy_old_mean=float(o.mean()),
                         knee_median=float(np.median(k)), greedy_c_median=float(np.median(c)),
                         greedy_old_median=float(np.median(o)), diff_mean=float(d.mean()), ci90=[lo, hi],
                         ci90_contexts=[clo, chi], runs=len({x[0] for x in keys}),
                         equivalent=bool(-MARGIN <= lo and hi <= MARGIN))
    # reproduction check (runs/article/r2_job.py): the old greedy recomputed next to greedy_c against the recorded one
    g_new = per_context(new, "greedy")
    both = sorted(set(g_old) & set(g_new))
    dev = [abs(g_old[x][j] - g_new[x][j]) for x in both for j in (0, 1)
           if np.isfinite(g_old[x][j]) and np.isfinite(g_new[x][j])]
    res["greedy_reproduction"] = dict(contexts=len(both), recorded=len(g_old), recomputed=len(g_new),
                                      max_abs_diff_pp=(float(max(dev)) if dev else None))
    res["greedy_c_feasible_pct"] = float(100 * np.mean([g_c[x][2] for x in keys]))
    res["knee_feasible_pct"] = float(100 * np.mean([knee[x][2] for x in keys]))
    res["decision"] = ("greedy_c sufficient (equivalent on both measures)"
                       if res["legit_kept_pct"]["equivalent"] and res["residual_risk_pct"]["equivalent"]
                       else "not equivalent: report the differences")
    o = Path(a.out)
    o.mkdir(parents=True, exist_ok=True)
    (o / "r2_greedy_constrained.json").write_text(json.dumps(res, indent=1))
    (o / "r2_greedy_constrained.md").write_text(report(res), encoding="utf-8")
    print(json.dumps(res, indent=1))


def report(res: dict) -> str:
    rp = res["greedy_reproduction"]
    L = ["# R2: Greedy с ограничениями «колена» против «колена» NSGA-II", "",
         f"Контекстов v2 — {res['contexts']} из {res['legit_kept_pct']['runs']} прогонов. «Колено» — среднее по 30 seed "
         "NSGA-II. d = «колено» − `greedy_c`, парно по контекстам. Основной 90 % интервал среднего d — кластерный "
         "бутстреп по прогонам (10 000 повторов, seed 0), рядом — бутстреп по контекстам. Эквивалентность (TOST, "
         f"α = 0,05) — если интервал по прогонам лежит в [−{res['margin_pp']:g}; +{res['margin_pp']:g}] п. п. по обеим "
         "мерам. Прежний Greedy (только физические ограничения) — для сравнения.", "",
         "| Мера | «колено», среднее | `greedy_c`, среднее | прежний Greedy, среднее | медианы: колено / greedy_c / прежний | "
         "d, среднее, п. п. | 90 % по прогонам | 90 % по контекстам | эквивалентны |", "|---|---|---|---|---|---|---|---|---|"]
    for key, name in (("legit_kept_pct", "сохранённый легитимный трафик, %"), ("residual_risk_pct", "остаточный риск, %")):
        r = res[key]
        L.append(f"| {name} | {r['knee_mean']:.2f} | {r['greedy_c_mean']:.2f} | {r['greedy_old_mean']:.2f} | "
                 f"{r['knee_median']:.2f} / {r['greedy_c_median']:.2f} / {r['greedy_old_median']:.2f} | "
                 f"{r['diff_mean']:+.2f} | [{r['ci90'][0]:+.2f}; {r['ci90'][1]:+.2f}] | "
                 f"[{r['ci90_contexts'][0]:+.2f}; {r['ci90_contexts'][1]:+.2f}] | {'да' if r['equivalent'] else 'нет'} |")
    L += ["", f"Решение: {res['decision']}.", "",
          f"Допустимых политик: «колено» {res['knee_feasible_pct']:.1f} %, `greedy_c` {res['greedy_c_feasible_pct']:.1f} %. "
          f"Проверка воспроизведения: прежний Greedy, пересчитанный тем же заданием, — {rp['recomputed']} контекстов, "
          f"записанный — {rp['recorded']}, общих {rp['contexts']}, наибольшее расхождение {rp['max_abs_diff_pp']} п. п.", ""]
    return "\n".join(L)


if __name__ == "__main__":
    main()
