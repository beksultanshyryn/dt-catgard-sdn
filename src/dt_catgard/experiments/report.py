"""Aggregate saved runs into tables: mean and 95 % bootstrap interval over seeds.

Every number comes from metrics.json files that were themselves computed from
the saved prediction files (the detection at FPR 1 % from the prediction files
directly), so each cell can be traced to the runs it averages.
Output: results/<dataset>/tables.md and tables.json.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Dict, List

import numpy as np
import pandas as pd

from ..calibration.metrics import bootstrap_ci
from ..config import Config
from ..models.baselines import BASELINE_DISPLAY
from ..schema import CLASSES, NORMAL
from ..utils.repro import write_json

MAIN_MODELS = ["random_forest", "cnn1d", "lstm", "cnn_lstm", "attention_lstm", "dtcatgard"]
# the same baselines on every input of DT-CATGARD (train.baseline_inputs = full: traffic and twin-state
# features with their masks and the freshness, no graph)
TWIN_MODELS = [m + "_twin" for m in MAIN_MODELS if m != "dtcatgard"]
ABLATION = [("ablation_A_traffic_temporal", "A: только трафик, без графа и внимания"),
            ("ablation_B_plus_twin", "B: + состояние двойника"),
            ("ablation_C_plus_graph", "C: + графовый контекст"),
            ("dtcatgard", "D: + внимание (полная модель)")]
REMOVAL = [("dtcatgard", "полная модель"),
           ("ablation_R_no_twin", "без состояния двойника"),
           ("ablation_R_no_graph", "без графового контекста"),
           ("ablation_R_no_twin_no_graph", "без двойника и без графа"),
           ("ablation_R_no_state_forecast", "прогноз без состояния двойника (λ_z = 0)")]


def _load(root: Path, model: str) -> List[Dict]:
    return [json.loads(p.read_text()) for p in sorted((root / model).glob("seed_*/metrics.json"))]


def _get(m: Dict, path: str):
    cur = m
    for k in path.split("."):
        if cur is None or k not in cur:
            return None
        cur = cur[k]
    return cur


def detected_at_fpr(root: Path, model: str, fpr: float = 0.01) -> List[float]:
    """Per seed, from the test predictions (predictions.csv): the share of the attack windows flagged as an
    attack at the threshold on the attack score 1 − p_normal (calibrated) at which at most `fpr` of the normal
    windows are flagged. A point of the ROC curve of attack against normal, read on the test part like ROC-AUC
    (nothing is chosen with it): detectors compared at the same rate of false alarms."""
    out = []
    for f in sorted((root / model).glob("seed_*/predictions.csv")):
        df = pd.read_csv(f, usecols=["y_true", "p_0"])
        y, s = df["y_true"].to_numpy(), 1.0 - df["p_0"].to_numpy(dtype=float)
        normal, attack = y == NORMAL, y != NORMAL
        if normal.any() and attack.any():
            thr = np.quantile(s[normal], 1.0 - fpr, method="higher")
            out.append(float((s[attack] > thr).mean()))
    return out


def _cell(runs: List[Dict], path: str, scale: float = 100.0, digits: int = 2) -> str:
    vals = [_get(r, path) for r in runs]
    vals = [v * scale for v in vals if v is not None]
    if not vals:
        return "—"
    ci = bootstrap_ci(vals)
    if ci["n"] == 1:
        return f"{ci['mean']:.{digits}f}"
    return f"{ci['mean']:.{digits}f} [{ci['lo']:.{digits}f}; {ci['hi']:.{digits}f}]"


def write_report(cfg: Config, log: Callable[[str], None] = print) -> str:
    root = Path(cfg.paths.runs_dir) / cfg.data.dataset
    res = Path(cfg.paths.results_dir) / cfg.data.dataset
    res.mkdir(parents=True, exist_ok=True)
    lines: List[str] = []
    out: Dict = {}
    split = root / "common" / "split.json"
    sp = json.loads(split.read_text()) if split.exists() else {}
    if cfg.data.source == "stand":
        about = ("Набор данных — записи прогонов испытательного стенда (Mininet, Open vSwitch, Ryu), собранные "
                 "этой реализацией (README, «Происхождение кода»); с таблицами диссертации их можно "
                 "сопоставлять только с учётом различий реализации, стенда и объёма данных.")
    else:
        about = ("Набор данных синтетический: числа показывают работу реализации и не сравнимы с таблицами "
                 "диссертации.")
    lines += [f"# Результаты: {cfg.data.dataset}", "",
              "Все значения — среднее по seed и 95 % бутстреп-интервал в скобках; посчитаны из сохранённых "
              "файлов предсказаний (runs/…/seed_XX/predictions.csv). " + about, ""]
    if sp:
        lines += [f"Разбиение: train {sp['n_train']}, val {sp['n_val']}, test {sp['n_test']} окон; "
                  f"дайджест {sp['digest'][:16]}; отпечаток набора {sp['dataset_fingerprint'][:16]}.", ""]
        test_dirs = [str(d).rstrip("/").split("/")[-1] for d in (sp.get("test_run_dirs") or []) if d]
        if sp.get("test_from") and test_dirs:
            lines += [f"Тестовая часть — прогоны, записанные позже обучающих: {', '.join(test_dirs)} (с {sp['test_from']}); "
                      "обучение и валидация — более ранние прогоны (валидация — последние по времени такты).", ""]
        elif sp.get("test_run") is not None and sp.get("test_run_dir"):
            lines += [f"Тестовая часть — прогон {str(sp['test_run_dir']).rstrip('/').split('/')[-1]} целиком "
                      "(leave-one-run-out); обучение и валидация — остальные прогоны.", ""]
        if sp.get("mode") == "random":
            lines += [f"**Контрольное разбиение, не протокол метода: окна перемешаны (seed {sp.get('random_seed')}) "
                      "и поделены без зазора между частями** (`data.split.mode = random`). Соседние окна, у которых "
                      f"{sp['window'] - 1} из {sp['window']} тактов общие, попадают и в обучение, и в тест — так "
                      "оценивают работы, перемешивающие записи. Сравнивать с разбиением по времени "
                      "(`results/<набор>/tables.md`).", ""]
        if sp.get("exclude_classes"):
            dr = sp.get("excluded_windows_dropped") or {}
            lines += [f"**Классы исключены из обучения и валидации (leave-one-attack-class-out): "
                      f"{', '.join(sp['exclude_classes'])}** — убраны все окна, в чьих тактах (вход и цель прогноза) "
                      f"есть такт этих классов ({dr.get('train', '?')} обучающих, {dr.get('val', '?')} валидационных); "
                      "модель их не видела, тестовая часть полная. Macro-F1 по пяти классам здесь не сравним с "
                      "полной моделью; смотреть stand/scripts/loaco_summary.py.", ""]
        test_counts = (sp.get("class_counts") or {}).get("test")
        if test_counts:
            lines += ["Окна тестовой части по классам: " + ", ".join(
                f"{c} {n}" for c, n in zip(CLASSES, test_counts)) + ".", ""]
            absent = [c for c, n in zip(CLASSES, test_counts) if n == 0]
            if absent:
                lines += [f"**В тестовой части нет окон классов: {', '.join(absent)}.** Macro-F1 усредняет по всем "
                          "пяти классам, поэтому здесь он не информативен; нужна более длинная серия прогонов "
                          "(ЗАПУСК.md, шаг 7).", ""]

    # main comparison (table 3.1 analogue)
    head = ["| Модель | seed | Accuracy | Macro-F1 | FPR | Обнаружено атак при FPR 1 % | ROC-AUC | PR-AUC |",
            "|---|---|---|---|---|---|---|---|"]
    lines += ["## Сравнение с базовыми моделями (аналог табл. 3.1), %", "",
              "FPR — доля нормальных окон теста, отнесённых к атаке (решение по наибольшей вероятности). «Обнаружено "
              "атак при FPR 1 %» — доля окон атак теста, отнесённых к атаке при пороге на 1 − p(норма), при котором "
              "ложные тревоги — не больше 1 % нормальных окон теста (точка ROC-кривой): модели сравниваются при одной "
              "частоте ложных тревог.", ""] + head

    def main_rows(models, key):
        out[key] = {}
        for m in models:
            runs = _load(root, m)
            if not runs:
                continue
            det = [dict(v=v) for v in detected_at_fpr(root, m)]
            row = dict(n=len(runs), accuracy=_cell(runs, "argmax.accuracy"), macro_f1=_cell(runs, "argmax.macro_f1"),
                       fpr=_cell(runs, "argmax.fpr"), detected_fpr1=_cell(det, "v"),
                       roc_auc=_cell(runs, "argmax.roc_auc", 1.0, 3), pr_auc=_cell(runs, "argmax.pr_auc", 1.0, 3))
            out[key][m] = row
            lines.append(f"| {BASELINE_DISPLAY.get(m, m)} | {row['n']} | {row['accuracy']} | {row['macro_f1']} | "
                         f"{row['fpr']} | {row['detected_fpr1']} | {row['roc_auc']} | {row['pr_auc']} |")
        lines.append("")

    main_rows(MAIN_MODELS, "main")
    if any(_load(root, m) for m in TWIN_MODELS):
        lines += ["## Базовые модели на входах DT-CATGARD, %", "",
                  "Те же модели, окна, разбиение, seed, SMOTE и протокол, но на всех входах DT-CATGARD: признаки "
                  "трафика и состояния двойника с масками и актуальность (`train.baseline_inputs = full`); графа "
                  "и архитектуры DT-CATGARD у них нет. Строка DT-CATGARD — для сравнения.", ""] + head
        main_rows(TWIN_MODELS + ["dtcatgard"], "twin_inputs")

    full = _load(root, "dtcatgard")
    if full:
        lines += ["## DT-CATGARD: калибровка и прогностическая ветвь", "",
                  "| Показатель | Значение |", "|---|---|",
                  f"| T_c | {_cell(full, 'calibration.temperature', 1.0, 3)} |",
                  f"| ECE на тесте до калибровки, % | {_cell(full, 'calibration.ece_test_before')} |",
                  f"| ECE на тесте после калибровки, % | {_cell(full, 'calibration.ece_test_after')} |",
                  f"| Macro-F1, порог вероятности без калибровки, % | {_cell(full, 'threshold_rule.uncalibrated.macro_f1')} |",
                  f"| Macro-F1, порог вероятности с калибровкой, % | {_cell(full, 'threshold_rule.calibrated.macro_f1')} |",
                  f"| ε (99-й перцентиль остатков нормы на валидации) | {_cell(full, 'forecast_branch.epsilon', 1.0, 3)} |",
                  f"| Доля нормальных тестовых окон выше ε, % | {_cell(full, 'forecast_branch.fpr_clean_normal_test')} |",
                  f"| Обнаружение (класс или ε), % атакующих окон | {_cell(full, 'combined.detection_rate')} |",
                  f"| FPR (класс или ε), % | {_cell(full, 'combined.fpr')} |",
                  f"| Задержка окна (кодировщик + 2 головы), мс | {_cell(full, 'latency.mean_ms', 1.0, 1)} |",
                  f"| Число параметров | {_cell(full, 'training.n_parameters', 1.0, 0)} |", ""]
        lines += ["Доля окон выше ε по классам (тест), %:", "",
                  "| Класс | Доля |", "|---|---|"]
        for c in ("Normal", "DDoS", "FlowTableSaturation", "ControlPlaneFlood", "PolicyViolation"):
            lines.append(f"| {c} | {_cell(full, 'forecast_branch.flag_rate_by_class.' + c)} |")
        lines.append("")
        lines += ["Macro-F1 по классам (полная модель), %:", "", "| Класс | Precision | Recall | F1 |", "|---|---|---|---|"]
        for c in ("Normal", "DDoS", "FlowTableSaturation", "ControlPlaneFlood", "PolicyViolation"):
            lines.append(f"| {c} | {_cell(full, f'argmax.per_class.{c}.precision')} | "
                         f"{_cell(full, f'argmax.per_class.{c}.recall')} | {_cell(full, f'argmax.per_class.{c}.f1')} |")
        lines.append("")

    # ablation (table 3.3 analogue)
    abl_rows = [(m, label, _load(root, m)) for m, label in ABLATION]
    if any(r for _, _, r in abl_rows[:3]):
        lines += ["## Абляция (аналог табл. 3.3), %", "",
                  "| Вариант | seed | Macro-F1 (argmax) | Macro-F1 (порог, FPR ≤ 1 % на валидации) | FPR | ECE до → после |",
                  "|---|---|---|---|---|---|"]
        out["ablation"] = {}
        for m, label, runs in abl_rows:
            if not runs:
                continue
            seeds_used = sorted(r["seed"] for r in runs)
            ece = f"{_cell(runs, 'calibration.ece_test_before')} → {_cell(runs, 'calibration.ece_test_after')}"
            row = dict(n=len(runs), macro_f1=_cell(runs, "argmax.macro_f1"),
                       thr=_cell(runs, "threshold_rule.uncalibrated.macro_f1"), fpr=_cell(runs, "argmax.fpr"))
            out["ablation"][m] = row
            lines.append(f"| {label} | {len(seeds_used)} | {row['macro_f1']} | {row['thr']} | {row['fpr']} | {ece} |")
        if full:
            lines.append(f"| E: + калибровка | {len(full)} | {_cell(full, 'argmax.macro_f1')} (argmax не меняется) | "
                         f"{_cell(full, 'threshold_rule.calibrated.macro_f1')} | {_cell(full, 'argmax.fpr')} | — |")
        lines.append("")

    rem_rows = [(m, label, _load(root, m)) for m, label in REMOVAL]
    if any(r for _, _, r in rem_rows[1:]):
        lines += ["## Абляция исключением компонента, %", "",
                  "Каждый вариант — полная модель без одного компонента; одни и те же окна, разбиение, seed и правило "
                  "выбора эпохи. «Прогноз при ε» — доля окон теста выше порога ε прогностической ветви, среднее по "
                  "четырём классам атак (в скобках — доля чистых нормальных окон выше ε).", "",
                  "| Вариант | seed | Macro-F1 (argmax) | FPR | ROC-AUC | прогноз при ε | ECE до → после |",
                  "|---|---|---|---|---|---|---|"]
        out["ablation_removal"] = {}
        for m, label, runs in rem_rows:
            if not runs:
                continue
            for r in runs:                       # mean flag rate of the forecasting branch over the attack classes
                fr = (_get(r, "forecast_branch.flag_rate_by_class") or {})
                att = [fr[c] for c in CLASSES[1:] if fr.get(c) is not None]
                r.setdefault("_derived", {})["forecast_attack_mean"] = sum(att) / len(att) if att else None
            row = dict(n=len(runs), macro_f1=_cell(runs, "argmax.macro_f1"), fpr=_cell(runs, "argmax.fpr"),
                       auc=_cell(runs, "argmax.roc_auc", scale=1.0, digits=3),
                       forecast="%s (чистая норма: %s)" % (_cell(runs, "_derived.forecast_attack_mean"),
                                                          _cell(runs, "forecast_branch.fpr_clean_normal_test")))
            out["ablation_removal"][m] = row
            ece = f"{_cell(runs, 'calibration.ece_test_before')} → {_cell(runs, 'calibration.ece_test_after')}"
            lines.append(f"| {label} | {len(runs)} | {row['macro_f1']} | {row['fpr']} | {row['auc']} | "
                         f"{row['forecast']} | {ece} |")
        lines.append("")

    lat = res / "latency.json"
    if lat.exists():
        d = json.loads(lat.read_text())
        lines += ["## Задержка шага решения по масштабам (аналог табл. 3.4), мс", "",
                  f"Устройство: {d.get('device')}; время внутри процесса (двойник → окно → модель → риск), "
                  "без сетевого пути до контроллера.", "",
                  "| Коммутаторы | Хосты | N | E | Двойник | Модель | Всего (среднее) | Всего (p95) |",
                  "|---|---|---|---|---|---|---|---|"]
        for r in d["rows"]:
            lines.append(f"| {r['n_switches']} | {r['n_hosts']} | {r['N']} | {r['E']} | {r['twin']['mean_ms']:.2f} | "
                         f"{r['model']['mean_ms']:.1f} | {r['total']['mean_ms']:.1f} | {r['total']['p95_ms']:.1f} |")
        lines.append("")
        out["latency"] = d

    rob = res / "robustness.json"
    if rob.exists():
        d = json.loads(rob.read_text())
        rows = d["rows"]
        if rows:
            def mean(key):
                vals = [r[key] for r in rows if r.get(key) is not None]
                return bootstrap_ci([v * 100 for v in vals]) if vals else None

            def fmt(ci):
                return "—" if ci is None else (f"{ci['mean']:.2f}" if ci["n"] == 1 else
                                               f"{ci['mean']:.2f} [{ci['lo']:.2f}; {ci['hi']:.2f}]")
            lines += ["## Устойчивость (аналог табл. 3.7), macro-F1 %", "",
                      "| Условие | Macro-F1 | Примечание |", "|---|---|---|",
                      f"| Без искажений | {fmt(mean('baseline_macro_f1'))} | |",
                      f"| 10 % пропусков признаков | {fmt(mean('missing10_macro_f1'))} | значение 0, маска 0 |",
                      f"| Отставание двойника 300 мс | {fmt(mean('lag300_macro_f1'))} | Freshness = "
                      f"{rows[0]['lag300_freshness']:.2f}; автоматизация заблокирована в "
                      f"{fmt(mean('lag300_automation_blocked_share'))} % случаев, где она была бы нужна |", ""]
            out["robustness"] = d

    resp = res / "response_benchmark.json"
    if resp.exists():
        d = json.loads(resp.read_text())
        lines += ["## Реагирование (аналог табл. 3.5)", "",
                  f"Контекстов: {d.get('n_contexts')}; источник: {d.get('source')}.", "",
                  "| Метод | Остаточный риск, % | Доп. задержка, мс | TCAM, % | Легитимный трафик, Мбит/с | Синтез, мс | Допустимых, % |",
                  "|---|---|---|---|---|---|---|"]
        for m, r in d["summary"].items():
            lines.append(f"| {m} | {r['residual_risk_pct']} | {r['added_latency_ms']} | {r['tcam_pct']} | "
                         f"{r['legit_mbps']} | {r['synthesis_ms']} | {r['feasible_pct']} |")
        lines.append("")
        out["response"] = d["summary"]

    for summ in sorted((root / "online").glob("run_*/summary.json")):
        d = json.loads(summ.read_text())
        write_json(str(res / f"online_{summ.parent.name}_summary.json"), d)
        lat = d.get("latency_total_ms") or {}
        lines += [f"## Алгоритм 1 целиком: воспроизведение запуска {d['run_id']} (тестовая часть)", "",
                  "| Показатель | Значение |", "|---|---|",
                  f"| Тактов (после прогрева) | {sum(v['ticks'] for v in d.get('by_class', {}).values())} |",
                  f"| Действия по тактам | {d['actions']} |",
                  f"| Эпизодов атак обнаружено | {d['episodes_detected']} из {d['episodes']} |",
                  f"| Медианная задержка обнаружения, с | {d['median_detection_delay_s']} |",
                  f"| Доля нормальных тактов с действием или оповещением, % | "
                  f"{100 * (d.get('normal_acting_tick_share') or 0):.1f} |",
                  f"| Ложных событий (серий) в час | {d['false_alarm_events_per_hour']} |",
                  f"| Политик применено (dry-run адаптер) | {d['responses_applied']} |",
                  f"| Заблокировано по актуальности | {d['blocked_by_freshness']} |",
                  f"| Задержка шага (двойник → ансамбль из {d['members']} моделей → риск), мс | "
                  f"{lat.get('mean', float('nan')):.1f} (p95 {lat.get('p95', float('nan')):.1f}) |", ""]
        lines += ["По классам: доля тактов с действием и точность класса:", "", "| Класс | Тактов | С действием, % | Класс верен, % |",
                  "|---|---|---|---|"]
        for c, v in d.get("by_class", {}).items():
            lines.append(f"| {c} | {v['ticks']} | {100 * v['acting_share']:.1f} | {100 * v['pred_accuracy']:.1f} |")
        lines.append("")
        out.setdefault("online", {})[summ.parent.name] = d

    text = "\n".join(lines)
    (res / "tables.md").write_text(text, encoding="utf-8")
    write_json(str(res / "tables.json"), out)
    log(f"saved {res / 'tables.md'}")
    return text
