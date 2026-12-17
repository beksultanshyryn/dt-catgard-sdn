"""Paired live series v2p (ЗАПУСК.md, «Реагирование на стенде», п. 6; declared 21.10.2026 before the series):
the same attack episode without response, with greedy blocking and with DT-CATGARD (NSGA-II, knee).

One seed repeats the scenario (background schedule, episode plan, attack parameters), so every seed was run
once per method and the episodes are compared pairwise by (run, episode id). Input: the per-response rows of
stand/scripts/response_eval.py for every arm (results/response_eval_v2p_<arm>.json) and, if present, the
resilience index (results/resilience_v2p_<arm>.json); the run checks (check.json) of runs/stand/v2p/<arm>/.

Unit of analysis: a triple of episodes with a measurement in all three arms. A triple is excluded if the run of
any arm failed its check (FAIL) or an episode lacks the measurement; the exclusions are reported.

Declared tests (one-sided, Holm over the family of four, alpha = 0.05):
  H1a  effect of DT-CATGARD > effect without response          Wilcoxon signed-rank on the pairs
  H1b  share recovered with DT-CATGARD > without response      exact McNemar (binomial on the discordant pairs)
  H2   legitimate loss of DT-CATGARD < that of greedy          Wilcoxon signed-rank on the pairs
  H3   effect of DT-CATGARD not worse than greedy by > 5 p.p.  Wilcoxon on (effect_DT − effect_greedy + 0.05) > 0
effect = measured_effect (reduction of the class's primary quantity after the response: traffic delivered to
the victim for DDoS, Packet-In of the attackers' switches for flow-table saturation and control-plane flood,
traffic of unapproved rules for policy violation); recovered = recovery_ms present (primary quantity at most
10 % of its level at the decision for at least 1 s); legitimate loss = 1 − legit_after / legit_pre_attack.

    python stand/scripts/paired_eval.py runs/stand/v2p --out results/paired_v2p.md
"""
from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List, Optional, Tuple

import numpy as np

ARMS = ("none", "greedy", "nsga2")
ARM_NAMES = {"none": "без ответа", "greedy": "Greedy", "nsga2": "DT-CATGARD (NSGA-II, колено)"}
CLASS_NAMES = {"DDoS": "DDoS", "FlowTableSaturation": "переполнение таблиц", "ControlPlaneFlood": "флуд контроллера",
               "PolicyViolation": "нарушение политики"}


def _num(x) -> Optional[float]:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def verdicts(series_dir: str, arm: str) -> Dict[str, str]:
    out = {}
    d = os.path.join(series_dir, arm)
    if not os.path.isdir(d):
        return out
    for run in sorted(os.listdir(d)):
        p = os.path.join(d, run, "check.json")
        if os.path.exists(p):
            out[run] = json.load(open(p)).get("verdict", "?")
    return out


def metrics(row: Dict) -> Dict[str, Optional[float]]:
    eff = _num(row.get("measured_effect"))
    pre, after = _num(row.get("legit_pre_attack")), _num(row.get("legit_after"))
    loss = (1.0 - after / pre) if (pre is not None and after is not None and pre > 0) else None
    rec = row.get("recovery_ms")
    return dict(effect=eff, recovered=None if eff is None else float(rec is not None),
                recovery_s=None if rec is None else float(rec) / 1000.0, legit_loss=loss,
                tcam_after=_num(row.get("tcam_after")), packet_in_after=_num(row.get("packet_in_after")))


def holm(ps: List[float]) -> List[float]:
    order = np.argsort(ps)
    m = len(ps)
    adj = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * ps[i]))
        adj[i] = running
    return adj


def q(vals, pct=True) -> str:
    v = np.asarray([x for x in vals if x is not None], dtype=float)
    if not len(v):
        return "—"
    s = 100.0 if pct else 1.0
    return "%.1f [%.1f; %.1f]" % (s * np.median(v), s * np.percentile(v, 25), s * np.percentile(v, 75))


def main(argv=None) -> int:
    from scipy import stats
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("series", help="runs/stand/v2p")
    ap.add_argument("--eval", default="results/response_eval_v2p_{arm}.json")
    ap.add_argument("--nri", default="results/resilience_v2p_{arm}.json")
    ap.add_argument("--out", default="results/paired_v2p.md")
    a = ap.parse_args(argv)

    rows: Dict[str, Dict[Tuple[str, int], Dict]] = {}
    for arm in ARMS:
        path = a.eval.format(arm=arm)
        if not os.path.exists(path):
            raise SystemExit(f"{path} not found: run response_eval.py for the arm first")
        rows[arm] = {(r["run"], int(r["id"])): r for r in json.load(open(path)) if r.get("method") == arm}
    checks = {arm: verdicts(a.series, arm) for arm in ARMS}
    keys = sorted(set.union(*(set(rows[arm]) for arm in ARMS)), key=lambda k: (k[0], k[1]))
    triples, excluded = [], []
    for k in keys:
        why = []
        for arm in ARMS:
            if checks[arm].get(k[0]) == "FAIL":
                why.append(f"{arm}: прогон FAIL")
            r = rows[arm].get(k)
            if r is None:
                why.append(f"{arm}: нет ответа")
            elif metrics(r)["effect"] is None or metrics(r)["legit_loss"] is None:
                why.append(f"{arm}: нет измерения")
        if why:
            excluded.append((k, "; ".join(why)))
            continue
        cls = rows["nsga2"][k]["cls"]
        triples.append(dict(run=k[0], id=k[1], cls=cls, kind=rows["nsga2"][k].get("kind"),
                            **{arm: metrics(rows[arm][k]) for arm in ARMS},
                            note=rows["nsga2"][k].get("note")))
    n = len(triples)
    if n == 0:
        raise SystemExit("no complete triples")

    def col(arm, key):
        return np.array([t[arm][key] for t in triples], dtype=float)

    eff = {arm: col(arm, "effect") for arm in ARMS}
    loss = {arm: col(arm, "legit_loss") for arm in ARMS}
    rec = {arm: col(arm, "recovered") for arm in ARMS}
    tests = []
    w = stats.wilcoxon(eff["nsga2"] - eff["none"], alternative="greater")
    tests.append(("H1а", "эффект DT-CATGARD больше, чем без ответа", "Уилкоксон по парам", float(w.statistic), float(w.pvalue),
                  f"медианы {100 * np.median(eff['nsga2']):.1f} % и {100 * np.median(eff['none']):.1f} %"))
    b = int(((rec["nsga2"] == 1) & (rec["none"] == 0)).sum())
    c = int(((rec["nsga2"] == 0) & (rec["none"] == 1)).sum())
    p_b = float(stats.binomtest(b, b + c, 0.5, alternative="greater").pvalue) if b + c > 0 else 1.0
    tests.append(("H1б", "доля восстановленных у DT-CATGARD больше, чем без ответа", "точный Мак-Немар", float(b), p_b,
                  f"{100 * rec['nsga2'].mean():.1f} % и {100 * rec['none'].mean():.1f} % (расходящихся пар {b} и {c})"))
    w = stats.wilcoxon(loss["greedy"] - loss["nsga2"], alternative="greater")
    tests.append(("H2", "потеря легитимного трафика у DT-CATGARD меньше, чем у Greedy", "Уилкоксон по парам",
                  float(w.statistic), float(w.pvalue),
                  f"медианы {100 * np.median(loss['nsga2']):.1f} % и {100 * np.median(loss['greedy']):.1f} %"))
    d = eff["nsga2"] - eff["greedy"] + 0.05
    w = stats.wilcoxon(d, alternative="greater") if np.any(d != 0) else None
    tests.append(("H3", "эффект DT-CATGARD не хуже Greedy более чем на 5 п.т.", "Уилкоксон для разности + 0,05",
                  float(w.statistic) if w else float("nan"), float(w.pvalue) if w else 1.0,
                  f"медиана разности {100 * np.median(eff['nsga2'] - eff['greedy']):+.1f} п.т."))
    adj = holm([t[4] for t in tests])

    L = ["# Парная живая серия v2p: одна и та же атака без ответа, с Greedy и с DT-CATGARD", "",
         "Объявлено 21.10.2026 до запуска (`ЗАПУСК.md`, «Реагирование на стенде», п. 6). Один seed повторяет сценарий "
         "(фон, план эпизодов, параметры атак), поэтому каждый seed записан трижды, по разу на метод, и эпизоды "
         "сравниваются попарно по (прогон, номер эпизода). Ответ — через 5 с после начала эпизода по классу и жертве "
         "сценария, откат в конце эпизода; измерения — `response_eval.py` (те же определения, что в табл. 3.5а).", "",
         f"Троек эпизодов с измерением во всех трёх методах: **{n}**; исключено: {len(excluded)}.", ""]
    if excluded:
        L += ["Исключённые тройки: " + "; ".join(f"{k[0]}/эп. {k[1]} ({why})" for k, why in excluded), ""]
    L += ["## Проверка объявленных гипотез", "",
          "| | гипотеза | критерий | статистика | p | p (Холм) | итог | наблюдение |", "|---|---|---|---|---|---|---|---|"]
    for (h, text, crit, stat, p, obs), pa in zip(tests, adj):
        L.append(f"| {h} | {text} | {crit} | {stat:.1f} | {p:.2g} | {pa:.2g} | "
                 f"{'подтверждена' if pa < 0.05 else 'не подтверждена'} | {obs} |")
    L += ["", "## По методам (все тройки), медиана [квартили]", "",
          "| Метод | эффект, % | восстановлено, % | время до восстановления, с | потеря легитимного, % | TCAM после, % |",
          "|---|---|---|---|---|---|"]
    for arm in ARMS:
        L.append(f"| {ARM_NAMES[arm]} | {q(eff[arm])} | {100 * rec[arm].mean():.1f} | "
                 f"{q([t[arm]['recovery_s'] for t in triples], pct=False)} | {q(loss[arm])} | "
                 f"{q([t[arm]['tcam_after'] for t in triples])} |")
    L += ["", "## По классам атак (описательно, без проверки)", "",
          "| Класс | троек | эффект, %: без ответа / Greedy / DT-CATGARD | восстановлено, %: без ответа / Greedy / DT-CATGARD | "
          "потеря легитимного, %: без ответа / Greedy / DT-CATGARD |", "|---|---|---|---|---|"]
    for cls in ("DDoS", "FlowTableSaturation", "ControlPlaneFlood", "PolicyViolation"):
        sub = [t for t in triples if t["cls"] == cls]
        if not sub:
            continue
        def med(arm, key):
            v = [t[arm][key] for t in sub if t[arm][key] is not None]
            return "—" if not v else f"{100 * np.median(v):.1f}"
        L.append(f"| {CLASS_NAMES.get(cls, cls)} | {len(sub)} | {med('none', 'effect')} / {med('greedy', 'effect')} / "
                 f"{med('nsga2', 'effect')} | "
                 + " / ".join(f"{100 * np.mean([t[arm]['recovered'] for t in sub]):.0f}" for arm in ARMS)
                 + f" | {med('none', 'legit_loss')} / {med('greedy', 'legit_loss')} / {med('nsga2', 'legit_loss')} |")
    nri_rows = []
    for arm in ARMS:
        p = a.nri.format(arm=arm)
        if os.path.exists(p):
            m = json.load(open(p)).get("methods", {}).get(arm)
            if m:
                nri_rows.append(f"| {ARM_NAMES[arm]} | {m['n']} | {m['recovered']} | {m['nri_median']:.3f} | "
                                f"{100 * m['d_thr_median']:.1f} |")
    if nri_rows:
        L += ["", "## Индекс устойчивости (2.22) по методам (описательно)", "",
              "| Метод | ответов | восстановлено | NRI, медиана | D_thr, %, медиана |", "|---|---|---|---|---|"] + nri_rows
    L += ["", "Проверки прогонов: " + "; ".join(f"{arm}: " + ", ".join(f"{r} {v}" for r, v in sorted(checks[arm].items()))
                                                 for arm in ARMS), ""]
    text = "\n".join(L)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    open(a.out, "w", encoding="utf-8").write(text)
    with open(os.path.splitext(a.out)[0] + ".json", "w", encoding="utf-8") as fh:
        json.dump(dict(triples=triples, excluded=[[list(k), why] for k, why in excluded],
                       tests=[dict(h=t[0], statistic=t[3], p=t[4], p_holm=pa) for t, pa in zip(tests, adj)]), fh, indent=1)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
