"""Three split protocols on the same models and seeds (docs/article_log.md, 31.10 16:44; descriptive): shuffled windows
(the control of the dissertation, runs/random_split), the split by time (the dissertation's protocol) and the split
grouped by runs (7 whole runs of v2 in the test, runs/article/grouped). Accuracy, macro-F1 and the share of attack
windows detected at FPR 1 %, as `dtcg report` wrote them (tables.json of each results_dir).

    python scripts/article_split_compare.py [--out results/article/split_compare.md]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, "src")
from dt_catgard.experiments.report import MAIN_MODELS  # noqa: E402
from dt_catgard.models.baselines import BASELINE_DISPLAY  # noqa: E402

DATASET = "stand_v2_fig3_1"
SPLITS = (("перемешанные окна", "results/random_split"), ("по времени", "results"),
          ("по прогонам", "results/article/grouped"))
MEASURES = (("accuracy", "Accuracy"), ("macro_f1", "Macro-F1"), ("detected_fpr1", "Обнаружено при FPR 1 %"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/article/split_compare.md")
    a = ap.parse_args()
    tables = {}
    for name, root in SPLITS:
        p = Path(root) / DATASET / "tables.json"
        if not p.exists():
            raise SystemExit(f"no {p}: run dtcg report first")
        tables[name] = json.loads(p.read_text())["main"]
    L = ["# Утечка при разбиении: три протокола на одних моделях и seed", "",
         "Перемешанные окна — все окна v2 перемешаны и поделены 70/10/20 без зазора; соседние окна (19 из 20 тактов "
         "общие) попадают и в обучение, и в тест. По времени — протокол диссертации: 70/10/20 по времени внутри "
         "каждого прогона с зазором. По прогонам — 7 прогонов v2 целиком в тесте (r01, r03, r06, r13, r17, r22, r26, "
         "выбраны случайно до обучения), валидация — последняя 1/8 тактов остальных прогонов. Тестовые окна у "
         "протоколов разные. Модели, seed (0–2), SMOTE и обучение одни и те же; базы — только на трафике. Среднее по "
         "seed и 95 % бутстреп-интервал, %. Описательно.", ""]
    for key, title in MEASURES:
        L += [f"## {title}", "", "| Модель | " + " | ".join(n for n, _ in SPLITS) + " |", "|---|" + "---|" * len(SPLITS)]
        for m in MAIN_MODELS:
            if not any(m in t for t in tables.values()):
                continue
            L.append(f"| {BASELINE_DISPLAY.get(m, m)} | " +
                     " | ".join(str(tables[n].get(m, {}).get(key, "—")) for n, _ in SPLITS) + " |")
        L.append("")
    seeds = {n: {m: v.get("n") for m, v in t.items()} for n, t in tables.items()}
    L += ["Число seed: " + "; ".join(f"{n} — " + ", ".join(f"{BASELINE_DISPLAY.get(m, m)} {k}" for m, k in s.items())
                                    for n, s in seeds.items()) + "."]
    text = "\n".join(L) + "\n"
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
