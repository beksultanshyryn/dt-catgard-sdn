"""Tables of the one-time evaluation on D-fresh (or of a pilot check), from the summary.json of
article.fresh_eval run. The tables are fixed before the opening (docs/article_log.md, 31.10): hypotheses A1-A3 and G1-G2
with Holm, every model on the declared measures, per class, LOACO, per kind, the counters, the repeat and stress strata.

    python scripts/article_fresh_report.py results/article/fresh/summary.json [--out results/article/fresh/summary.md]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROLE_NAMES = {"full": "DT-CATGARD", "no_twin": "без состояния двойника", "no_graph": "без передачи сообщений",
              "best_twin": "лучшая база, входы двойника", "best_flow": "лучшая база, только трафик"}
MAIN = (("macro_f1", "macro-F1", 1), ("mcc", "MCC", 1), ("tpr_at_fpr1", "TPR при FPR 1 %", 1),
        ("fpr_at_fpr1", "факт. FPR", 2), ("tpr_at_fpr0.1", "TPR при FPR 0,1 %", 1), ("fpr_at_fpr0.1", "факт. FPR", 3),
        ("pauc_fpr1", "pAUC ≤ 1 %", 1), ("pauc_fpr0.1", "pAUC ≤ 0,1 %", 1),
        ("precision_at_fpr1_prev1", "precision, π 1 %", 1), ("episodes_detected_half", "эпизодов ≥ ½", 1),
        ("delay_median_s", "задержка, медиана, с", None), ("delay_p95_s", "задержка, p95, с", None),
        ("alarms_per_hour", "тревог в час", None), ("ece", "ECE", 1))
EXTRA = (("tpr_oracle_fpr1", "оракульный TPR, FPR 1 %", 1), ("tpr_oracle_fpr0.1", "оракульный TPR, FPR 0,1 %", 1),
         ("precision_at_fpr1_prev0.1", "precision, π 0,1 %", 1), ("precision_at_fpr0.1_prev1", "precision при 0,1 %, π 1 %", 1),
         ("precision_at_fpr0.1_prev0.1", "precision при 0,1 %, π 0,1 %", 1), ("episodes_detected_any", "эпизодов ≥ 1 окна", 1),
         ("delay_mean_s", "задержка, среднее, с", None), ("alarms_per_hour_gap1", "тревог в час, пауза 1 с", None),
         ("alarms_per_hour_gap5", "тревог в час, пауза 5 с", None), ("alarms_per_hour_tail0", "тревог в час, хвост 0 с", None),
         ("alarms_per_hour_tail10", "тревог в час, хвост 10 с", None), ("fpr_argmax", "FPR argmax", 2),
         ("ece_raw", "ECE до калибровки", 1))
CLASS = (("tpr_at_fpr1", "TPR при FPR 1 %"), ("tpr_at_fpr0.1", "TPR при FPR 0,1 %"), ("tpr_oracle_fpr1", "оракульный TPR, 1 %"),
         ("pauc_fpr1", "pAUC ≤ 1 %"), ("pauc_fpr0.1", "pAUC ≤ 0,1 %"), ("episodes_detected_half", "эпизодов ≥ ½"))


def cell(d, scale) -> str:
    """value [95 % interval]; scale 1: share in % with 1 decimal, 2/3: share in % with 2/3 decimals, None: as is."""
    if not d or d.get("value") is None:
        return "—"
    v, lo, hi = d["value"], d.get("lo"), d.get("hi")
    if scale is None:
        f = lambda x: f"{x:.2f}"                                         # noqa: E731
    else:
        f = lambda x: f"{100 * x:.{scale}f}"                             # noqa: E731
    if lo is None or hi is None:
        return f(v)
    return f"{f(v)} [{f(lo)}; {f(hi)}]"


def hyp_table(h: dict) -> list:
    L = ["| Гипотеза | A | B | мера | seed | разность [95 %] | нижняя граница, одност. | p одност. | p Холма | итог |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for k in ("A1", "A2", "A3", "G1", "G2"):
        if k not in h:
            L.append(f"| {k} | — | — | — | — | не оценивалась | — | — | — | — |")
            continue
        r = h[k]
        ok = r.get("p_holm") is not None and r["p_holm"] < 0.05
        L.append(f"| {k} | {r['a']} | {r['b']} | {r['measure']} | {r['seeds']} | {100*r['diff']:+.2f} [{100*r['lo']:+.2f}; "
                 f"{100*r['hi']:+.2f}] п. п. | {100*r['lo_one_sided']:+.2f} | {r['p_one_sided']:.3g} | {r['p_holm']:.3g} | "
                 f"{'подтверждена' if ok else 'не подтверждена'} |")
    return L


def model_table(table: dict, cols, models=None) -> list:
    models = models or list(table)
    L = ["| Модель | " + " | ".join(n for _, n, _ in cols) + " |", "|---|" + "---|" * len(cols)]
    for m in models:
        if m not in table:
            continue
        L.append(f"| {m} | " + " | ".join(cell(table[m].get(k), s) for k, _, s in cols) + " |")
    return L


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("summary")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    d = json.loads(Path(a.summary).read_text())
    man = json.loads(Path(d["manifest"]).read_text()) if Path(d["manifest"]).exists() else {}
    roles = man.get("roles", {})
    L = [f"# Однократная оценка: {d['set']}", "",
         f"Манифест `{d['manifest']}`; оценено {d['evaluated']}; окон {d['windows']}, блоков {d['blocks']}. "
         "Значение — среднее по seed, в скобках 95 % интервал иерархического блочного бутстрепа (seed и блоки). "
         "Доли — в процентах.", ""]
    if roles:
        L += ["Роли: " + "; ".join(f"{ROLE_NAMES.get(k, k)} — `{v}`" for k, v in roles.items() if v) + ".", ""]
    L += ["## Гипотезы (семейства A и G, поправка Холма внутри семейства)", ""] + hyp_table(d["hypotheses"])
    order = [roles.get(k) for k in ("full", "no_twin", "no_graph", "best_twin", "best_flow") if roles.get(k)]
    order = list(dict.fromkeys(order + [m for m in d["table"]]))
    L += ["", "## Все модели: основные меры", ""] + model_table(d["table"], MAIN, order)
    L += ["", "## Все модели: дополнительные меры (описательно)", ""] + model_table(d["table"], EXTRA, order)
    L += ["", "## По классам атак (каждый класс против всех нормальных окон)", ""]
    for c in ("DDoS", "FlowTableSaturation", "ControlPlaneFlood", "PolicyViolation"):
        L += ["", f"### {c}", "", "| Модель | " + " | ".join(n for _, n in CLASS) + " |", "|---|" + "---|" * len(CLASS)]
        for m in order:
            pc = d["per_class"].get(m, {}).get(c)
            if pc:
                L.append(f"| {m} | " + " | ".join(cell(pc.get(k), 1) for k, _ in CLASS) + " |")
    L += ["", "## Невиданный класс (LOACO)", "",
          "Флаги модели LOACO (argmax или остаток прогноза выше ε) на эпизодах исключённого класса:", "",
          "| Класс | эпизодов | окон | seed | помечено окон [95 %] | как свой класс | эпизодов ≥ ½ |", "|---|---|---|---|---|---|---|"]
    for c, r in d.get("loaco", {}).items():
        det = r.get("detected") or {}
        own = r.get("as_own_class") or {}
        L.append(f"| {c} | {r.get('episodes')} | {r.get('windows')} | {r.get('seeds')} | "
                 f"{100*det.get('rate', float('nan')):.1f} [{100*det.get('lo', float('nan')):.1f}; {100*det.get('hi', float('nan')):.1f}] | "
                 f"{100*own.get('rate', float('nan')):.1f} | {100*r.get('episodes_half_detected', float('nan')):.1f} |")
    L += ["", "Меры класса при порогах валидации (модель LOACO, автоэнкодер, полная модель):", ""]
    for c, r in d.get("loaco_table", {}).items():
        L += ["", f"### {c}", "", "| Модель | " + " | ".join(n for _, n in CLASS) + " |", "|---|" + "---|" * len(CLASS)]
        for who, v in r.items():
            if isinstance(v, dict) and any(isinstance(x, dict) for x in v.values()):
                L.append(f"| {who} | " + " | ".join(cell(v.get(k), 1) for k, _ in CLASS) + " |")
    L += ["", "Счёты при равной FPR валидации (точечно, среднее по seed):", "",
          "| Класс | модель:счёт | TPR при FPR 1 % | факт. FPR | pAUC ≤ 1 % | TPR при FPR 0,1 % | факт. FPR | pAUC ≤ 0,1 % |",
          "|---|---|---|---|---|---|---|---|"]
    for c, r in d.get("loaco_scores", {}).items():
        for who, v in r.items():
            L.append(f"| {c} | {who} | {100*v['tpr_at_fpr1']:.1f} | {100*v['fpr_at_fpr1']:.2f} | {100*v['pauc_fpr1']:.2f} | "
                     f"{100*v['tpr_at_fpr0.1']:.1f} | {100*v['fpr_at_fpr0.1']:.3f} | {100*v['pauc_fpr0.1']:.3f} |")
    L += ["", "## По видам атак (точечно, среднее по seed)", ""]
    for m in order[:5]:
        pk = d.get("per_kind", {}).get(m)
        if not pk:
            continue
        L += ["", f"### {m}", "", "| Вид | эпизодов | окон | TPR при FPR 1 % | pAUC ≤ 1 % | эпизодов ≥ ½ |", "|---|---|---|---|---|---|"]
        for k, v in sorted(pk.items()):
            L.append(f"| {k} | {v['episodes']:.0f} | {v['windows']:.0f} | {100*v['tpr_at_fpr1']:.1f} | {100*v['pauc_fpr1']:.1f} | "
                     f"{100*v['episodes_detected_half']:.1f} |")
    c = d.get("counts", {})
    if c:
        t = c["test"]
        L += ["", "## Счётчики", "",
              f"Тест: нормальных окон {t['normal_windows']}, окон атак {t['attack_windows']}, блоков нормы {t['normal_blocks']}, "
              f"блоков атак {t['attack_blocks']}.", "",
              "| Модель | нормальных окон валидации | выше порога 1 % | выше порога 0,1 % |", "|---|---|---|---|"]
        for m, v in c.get("validation", {}).items():
            L.append(f"| {m} | {' / '.join(str(x['normal_windows']) for x in v)} | {' / '.join(str(x['above_fpr1']) for x in v)} | "
                     f"{' / '.join(str(x['above_fpr0.1']) for x in v)} |")
    for extra, title in (("repeat", "Повтор (seed 601–608 записаны дважды)"), ("stress", "Стресс-часть (только DDoS)")):
        if extra in d:
            L += ["", f"## {title}", ""] + model_table(d[extra], MAIN, order)
    text = "\n".join(L) + "\n"
    out = Path(a.out) if a.out else Path(a.summary).with_suffix(".md")
    out.write_text(text, encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
