"""Split by time (the protocol of the method) against the control split with shuffled windows
(data.split.mode = random, stand/scripts/reviewer_controls.sh): accuracy and macro-F1 of every model, as
`dtcg report` wrote them (results/<data set>/tables.json, results/random_split/<data set>/tables.json).

    python stand/scripts/split_compare.py --dataset stand_v2_fig3_1 --out results/random_split/stand_v2_fig3_1/split_compare.md
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from dt_catgard.experiments.report import MAIN_MODELS  # noqa: E402
from dt_catgard.models.baselines import BASELINE_DISPLAY  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--results", default="results", help="results_dir of the split by time")
    ap.add_argument("--random", default="results/random_split", help="results_dir of the shuffled split")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    t_path, r_path = Path(a.results) / a.dataset / "tables.json", Path(a.random) / a.dataset / "tables.json"
    for p in (t_path, r_path):
        if not p.exists():
            raise SystemExit(f"no {p}: run dtcg report first")
    t, r = json.loads(t_path.read_text())["main"], json.loads(r_path.read_text())["main"]
    L = [f"# Разбиение по времени против перемешанных окон: {a.dataset}", "",
         "По времени — протокол метода: 70/10/20 по времени с зазором между частями. Перемешанные окна — контроль "
         "(`data.split.mode = random`): все окна перемешаны и поделены 70/10/20 без зазора, поэтому соседние окна "
         "(19 из 20 тактов общие) попадают и в обучение, и в тест — так оценивают работы, перемешивающие записи. "
         "Модели, seed, SMOTE и протокол обучения одни и те же. Среднее по seed и 95 % бутстреп-интервал, %; "
         "«обнаружено при FPR 1 %» — доля окон атак, отнесённых к атаке, когда ложные тревоги — не больше 1 % "
         "нормальных окон (как в tables.md).", "",
         "| Модель | Accuracy, по времени | Accuracy, перемешанные окна | Macro-F1, по времени | "
         "Macro-F1, перемешанные окна | Обнаружено при FPR 1 %, по времени | Обнаружено при FPR 1 %, "
         "перемешанные окна |", "|---|---|---|---|---|---|---|"]
    for m in MAIN_MODELS:
        if m not in t and m not in r:
            continue
        a_t, a_r = t.get(m, {}), r.get(m, {})
        L.append(f"| {BASELINE_DISPLAY.get(m, m)} | {a_t.get('accuracy', '—')} | {a_r.get('accuracy', '—')} | "
                 f"{a_t.get('macro_f1', '—')} | {a_r.get('macro_f1', '—')} | {a_t.get('detected_fpr1', '—')} | "
                 f"{a_r.get('detected_fpr1', '—')} |")
    text = "\n".join(L) + "\n"
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
