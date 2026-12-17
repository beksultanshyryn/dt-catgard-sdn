"""Power of the article's confirmatory comparisons A1–A3 on the fresh test D-fresh, before it is opened
(article protocol, docs/article_protocol.md, item П2).

D-fresh (the dry / no-response arms of the live series, 64 runs) is not read here. Its size is projected
from the pilot test of v2 (runs/stand_v2_fig3_1, the predictions of the dissertation models) with the
hierarchical block bootstrap of experiments/significance.py: blocks are attack episodes and normal
stretches, drawn with replacement within each class, and the seeds are drawn with replacement. Only the
number of blocks drawn per class changes, from the pilot's to the composition of D-fresh (episodes per class
from the scenario logs, normal stretches = episodes + runs). The pilot effect sizes are not assumed for
D-fresh: the result is the standard error of each difference at that size, the smallest effect found with
80 % power at the one-sided level 0.05 / 3 (Holm's first step, the most demanding), and the power at the
pilot effect. The seed part of the variance is reported for the pilot's 3 seeds and scaled to 10 seeds.

    python scripts/article_power.py [--root runs/stand_v2_fig3_1] [--out results/article] [--boot 4000]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dt_catgard.experiments.significance import (blocks_of, block_stats, load_predictions,  # noqa: E402
                                                 metrics_from)

# A1: twin state (full model minus the model without it); A2: DT-CATGARD minus the closest baseline on the
# same inputs in the pilot; A3: that baseline on the twin inputs minus on traffic only
COMPARISONS = [("A1", "dtcatgard", "ablation_R_no_twin"),
               ("A2", "dtcatgard", "cnn_lstm_twin"),
               ("A3", "cnn_lstm_twin", "cnn_lstm")]
# D-fresh, from the scenario logs (protocol, section 1): attack episodes per class index of schema.CLASSES
# (1 DDoS, 2 flow-table saturation, 3 control-plane flood, 4 policy violation); normal stretches = episodes + runs
FRESH = {1: 127, 2: 131, 3: 128, 4: 131}
FRESH_RUNS = 64
Z_ALPHA = 2.1280      # one-sided, alpha = 0.05 / 3
Z_POWER = 0.8416      # 80 % power


def weights(block_label: np.ndarray, sizes: dict, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """(n_boot, n_blocks) multiplicities: sizes[c] blocks drawn with replacement among the blocks of class c."""
    w = np.zeros((n_boot, len(block_label)))
    for c, m in sizes.items():
        idx = np.flatnonzero(block_label == c)
        w[:, idx] = rng.multinomial(m, np.full(len(idx), 1.0 / len(idx)), size=n_boot)
    return w


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/stand_v2_fig3_1")
    ap.add_argument("--out", default="results/article")
    ap.add_argument("--boot", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    root = Path(a.root)
    models = sorted({m for _, x, y in COMPARISONS for m in (x, y)})
    preds = {m: load_predictions(root, m) for m in models}
    ref = next(iter(preds[models[0]].values()))
    ids = ref["id"].to_numpy()
    for m, seeds in preds.items():
        for s, df in seeds.items():
            assert np.array_equal(df["id"].to_numpy(), ids), (m, s, "other test windows")
    block, label = blocks_of(ref)
    n_blocks = len(label)
    pilot = {int(c): int((label == c).sum()) for c in np.unique(label)}
    episodes = sum(v for c, v in FRESH.items())
    fresh = dict(FRESH)
    fresh[0] = episodes + FRESH_RUNS
    rng = np.random.default_rng(a.seed)
    designs = {"pilot": weights(label, pilot, a.boot, rng), "fresh": weights(label, fresh, a.boot, rng)}
    full = np.ones((1, n_blocks))
    rep, point = {}, {}
    for m in models:
        st = {s: block_stats(df, block, n_blocks) for s, df in preds[m].items()}
        point[m] = float(np.mean([metrics_from(st[s], full)["macro_f1"][0] for s in st]))
        rep[m] = {d: np.stack([metrics_from(st[s], w)["macro_f1"] for s in sorted(st)]) for d, w in designs.items()}
    seeds = sorted(preds[models[0]])
    draw = rng.integers(0, len(seeds), size=(a.boot, len(seeds)))
    out = dict(root=str(root), boot=a.boot, pilot_blocks=pilot, fresh_blocks=fresh, seeds=len(seeds), comparisons=[])
    lines = ["# Мощность сравнений A1–A3 на свежем тесте (протокол статьи, П2)", "",
             f"Предсказания пилотного теста v2 ({len(ids)} окон, {n_blocks} блоков: {pilot}); D-fresh не читался.",
             f"Блоков на D-fresh: {fresh} (эпизоды по классам из журналов сценариев; нормальных = эпизоды + "
             f"{FRESH_RUNS} прогона). Бутстреп: {a.boot} повторов, seed {a.seed}; α = 0,05 / 3 односторонне.", "",
             "| Гипотеза | Сравнение | Эффект в пилоте, п.п. | SE пилот (3 seed), п.п. | SE D-fresh (3 seed) | "
             "SE D-fresh (10 seed) | Наименьший эффект с мощностью 80 % (10 seed) | Мощность при эффекте пилота |",
             "|---|---|---|---|---|---|---|---|"]
    for h, x, y in COMPARISONS:
        eff = 100 * (point[x] - point[y])
        row = dict(hypothesis=h, a=x, b=y, pilot_effect_pp=eff)
        for d in designs:
            seeded = 100 * (rep[x][d][draw.T, np.arange(a.boot)[None, :]].mean(axis=0)
                            - rep[y][d][draw.T, np.arange(a.boot)[None, :]].mean(axis=0))
            fixed = 100 * (rep[x][d].mean(axis=0) - rep[y][d].mean(axis=0))
            v_seed = max(0.0, seeded.var(ddof=1) - fixed.var(ddof=1))
            row[d] = dict(se_3seeds=float(seeded.std(ddof=1)), se_blocks_only=float(fixed.std(ddof=1)),
                          se_10seeds=float(np.sqrt(fixed.var(ddof=1) + v_seed * len(seeds) / 10)),
                          ci95_3seeds=[float(np.percentile(seeded, 2.5)), float(np.percentile(seeded, 97.5))])
        f = row["fresh"]
        from math import erf, sqrt
        phi = lambda z: 0.5 * (1 + erf(z / sqrt(2)))  # noqa: E731
        row["mde80_10seeds_pp"] = (Z_ALPHA + Z_POWER) * f["se_10seeds"]
        row["power_at_pilot_effect"] = phi(eff / f["se_10seeds"] - Z_ALPHA)
        out["comparisons"].append(row)
        lines.append(f"| {h} | {x} − {y} | {eff:+.2f} | {row['pilot']['se_3seeds']:.2f} | {f['se_3seeds']:.2f} | "
                     f"{f['se_10seeds']:.2f} | {row['mde80_10seeds_pp']:.2f} | {row['power_at_pilot_effect']:.3f} |")
    lines += ["", "Проверка: интервал пилота при пилотном размере (3 seed) должен совпасть с significance.md: "
              + "; ".join(f"{r['hypothesis']} [{r['pilot']['ci95_3seeds'][0]:+.2f}; {r['pilot']['ci95_3seeds'][1]:+.2f}]"
                          for r in out["comparisons"]) + ".",
              "SE для 10 seed: дисперсия по блокам плюс доля seed, уменьшенная в 10/3 раза. Эффект пилота для D-fresh "
              "не предполагается; мощность при нём дана для справки."]
    o = Path(a.out)
    o.mkdir(parents=True, exist_ok=True)
    (o / "power_fresh.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    (o / "power_fresh.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
