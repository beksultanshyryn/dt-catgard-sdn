"""Resilience index (2.22) of the live series with response, per response and per method:

    NRI = 0.50 · A_det + 0.25 · max(0, 1 − T_rec / T_ref) + 0.25 · (1 − D_thr)

A_det  -- macro-F1 of the detector on the test part of the data set the ensemble was trained on
          (results/<data set>/tables.json, DT-CATGARD; the same for every response: the detector does not
          depend on the response method);
T_rec  -- time from the start of the attack to recovery: the detection delay of algorithm 1 on the recorded
          runs of the test part (results/<data set>/online_stand/summary.json, median per kind of attack,
          else per class) + synthesis of the policy + time from the REST call until the attack traffic is
          at or below 10 % of its level before the response (results/response_eval_<series>.json,
          recovery_ms); an episode that did not recover within the record has T_rec = ∞ (term 0);
D_thr  -- loss of legitimate throughput relative to the traffic before the attack, 1 − after / before,
          clipped to [0, 1] (the same column as in response_eval).

    python stand/scripts/resilience_index.py --series v2r --dataset stand_v2_fig3_1 --t-ref 5 \\
        --out results/resilience_v2r.md
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

METHOD_NAMES = {"greedy": "жадная блокировка", "nsga2": "NSGA-II (колено)", "nsga2k": "NSGA-II (колено (2.17))",
                "nsga2r": "NSGA-II (колено среди восстанавливающих, (2.17′))", "template": "шаблон уровня 1",
                "none": "без ответа"}
METHOD_ORDER = ("greedy", "nsga2", "nsga2k", "nsga2r", "template", "none")


def methods_of(rows):
    """Methods present in the rows, in the order of METHOD_ORDER (unknown names after them)."""
    present = {r["method"] for r in rows}
    return [m for m in METHOD_ORDER if m in present] + sorted(present - set(METHOD_ORDER))


def _q(v: List[float]) -> str:
    a = np.asarray([x for x in v if x is not None and np.isfinite(x)], dtype=float)
    if not len(a):
        return "—"
    return f"{np.median(a):.3f} [{np.percentile(a, 25):.3f}; {np.percentile(a, 75):.3f}]"


def detection_delays(summary_path: Path) -> Dict[str, float]:
    """Median detection delay (s) per kind "Class:kind" and per class, from algorithm 1's summary.json."""
    S = json.loads(summary_path.read_text())
    per_kind: Dict[str, List[float]] = {}
    per_cls: Dict[str, List[float]] = {}
    for s in S:
        for k, v in s["by_kind"].items():
            if v.get("median_delay_s") is not None:
                per_kind.setdefault(k, []).append(float(v["median_delay_s"]))
                per_cls.setdefault(k.split(":")[0], []).append(float(v["median_delay_s"]))
    out = {k: float(np.median(v)) for k, v in per_kind.items()}
    out.update({c: float(np.median(v)) for c, v in per_cls.items()})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--series", default="v2r")
    ap.add_argument("--dataset", default="stand_v2_fig3_1")
    ap.add_argument("--t-ref", type=float, default=5.0, help="T_ref of (2.22), s")
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    res = Path(a.results)
    tables = json.loads((res / a.dataset / "tables.json").read_text())
    a_det_cell = tables["main"]["dtcatgard"]["macro_f1"]
    a_det = float(a_det_cell.split(" ")[0]) / 100.0
    delays = detection_delays(res / a.dataset / "online_stand" / "summary.json")
    ev = json.loads((res / f"response_eval_{a.series}.json").read_text())
    rows = []
    for r in ev:
        cls, kind, m = r["cls"], r.get("kind"), r["method"]
        d_det = delays.get(f"{cls}:{kind}", delays.get(cls))
        if d_det is None:
            continue
        rec = r.get("recovery_ms")
        syn = r.get("synthesis_ms") or 0.0
        if m == "none":
            t_rec = float("inf")
        elif rec is None:
            t_rec = float("inf")
        else:
            t_rec = d_det + syn / 1000.0 + float(rec) / 1000.0
        term_t = max(0.0, 1.0 - t_rec / a.t_ref) if np.isfinite(t_rec) else 0.0
        pre, after = r.get("legit_pre_attack"), r.get("legit_after")
        d_thr = None if not pre else float(np.clip(1.0 - float(after) / float(pre), 0.0, 1.0))
        if d_thr is None:
            continue
        nri = 0.5 * a_det + 0.25 * term_t + 0.25 * (1.0 - d_thr)
        rows.append(dict(method=m, cls=cls, kind=kind, run=r["run"], id=r["id"], d_det=d_det, t_rec=t_rec,
                         term_t=term_t, d_thr=d_thr, nri=nri))
    L = [f"# Индекс устойчивости (2.22): серия {a.series}, набор {a.dataset}", "",
         f"NRI = 0,50·A_det + 0,25·max(0, 1 − T_rec/T_ref) + 0,25·(1 − D_thr), T_ref = {a.t_ref:g} с. "
         f"A_det = {a_det:.3f} — macro-F1 DT-CATGARD на тестовой части ({a_det_cell} %), одинаков для всех "
         "методов: детектор от метода реагирования не зависит. T_rec — задержка обнаружения алгоритма 1 на "
         "записанных прогонах тестовой части (медиана по виду атаки) + синтез политики + время от вызова REST до "
         "снижения трафика атаки до ≤ 10 % (живая серия); эпизод без восстановления — T_rec = ∞ (слагаемое 0). "
         "D_thr — потеря легитимного трафика относительно трафика до атаки. Медиана [квартили] по ответам.", "",
         "| Метод | ответов | восстановлено | T_rec, с (восстановленные) | 0,25·max(0, 1 − T_rec/T_ref) | D_thr | "
         "0,25·(1 − D_thr) | **NRI** | NRI, среднее |", "|---|---|---|---|---|---|---|---|---|"]
    out: Dict[str, Dict] = {}
    for m in methods_of(rows):
        rs = [r for r in rows if r["method"] == m]
        if not rs:
            continue
        fin = [r["t_rec"] for r in rs if np.isfinite(r["t_rec"])]
        out[m] = dict(n=len(rs), recovered=len(fin), nri_median=float(np.median([r["nri"] for r in rs])),
                      nri_mean=float(np.mean([r["nri"] for r in rs])),
                      d_thr_median=float(np.median([r["d_thr"] for r in rs])))
        L.append(f"| {METHOD_NAMES.get(m, m)} | {len(rs)} | {len(fin)} из {len(rs)} | {_q(fin)} | "
                 f"{_q([0.25 * r['term_t'] for r in rs])} | {_q([r['d_thr'] for r in rs])} | "
                 f"{_q([0.25 * (1 - r['d_thr']) for r in rs])} | **{_q([r['nri'] for r in rs])}** | "
                 f"{np.mean([r['nri'] for r in rs]):.3f} |")
    L += ["", "## По классам атак, NRI (медиана [квартили])", "",
          "| Класс | " + " | ".join(METHOD_NAMES.get(m, m) for m in methods_of(rows)) + " |",
          "|---|" + "---|" * len(methods_of(rows))]
    for cls in ("DDoS", "FlowTableSaturation", "ControlPlaneFlood", "PolicyViolation"):
        cells = []
        for m in methods_of(rows):
            rs = [r["nri"] for r in rows if r["method"] == m and r["cls"] == cls]
            cells.append(_q(rs) + (f" (n={len(rs)})" if rs else ""))
        L.append(f"| {cls} | " + " | ".join(cells) + " |")
    L += ["", "Верхняя граница индекса при этом детекторе: 0,5·A_det + 0,5 = "
          f"{0.5 * a_det + 0.5:.3f} (мгновенное восстановление без потерь); без ответа слагаемое T_rec равно 0, "
          "и индекс отражает только потери от самой атаки.", ""]
    text = "\n".join(L)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(text, encoding="utf-8")
        Path(a.out).with_suffix(".json").write_text(json.dumps(dict(a_det=a_det, t_ref=a.t_ref, methods=out,
                                                                    responses=rows), ensure_ascii=False, indent=1))
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
