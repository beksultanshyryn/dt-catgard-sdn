"""Figure of the paired live series v2p (section 3.5): the same 64 episodes without response, with Greedy blocking and
with the NSGA-II knee (one seed = one scenario, every seed recorded once per method), from results/response_eval_v2p_*.json:
  а) reduction of the class's primary quantity after the response (measured_effect), every episode a point, the
     median a bar; the pairs of the same episode joined by thin lines;
  б) loss of legitimate traffic after the response against the level before the attack.
The hypothesis tests (one-sided, Holm) are read from results/paired_v2p.json.

    python stand/scripts/paired_figure.py --out results/paired_v2p [--lang kk|ru]
"""
from __future__ import annotations

import argparse
import json
import os
from typing import Dict, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
ARMS = ("none", "greedy", "nsga2")
L = {
    "kk": dict(names={"none": "жауапсыз\n(бақылау)", "greedy": "Greedy\nбұғаттау", "nsga2": "NSGA-II\n«иілім»"},
               a="а) Шабуыл әсерінің төмендеуі", b="б) Заңды трафиктің жоғалуы",
               ya="сыныптың негізгі шамасының төмендеуі, %", yb="шабуылға дейінгі деңгейден жоғалу, %",
               med="медиана", n="эпизодтар: {n} үштік (8 seed × 3 әдіс)"),
    "ru": dict(names={"none": "без ответа\n(контроль)", "greedy": "Greedy", "nsga2": "NSGA-II\n«колено»"},
               a="а) Снижение действия атаки", b="б) Потеря легитимного трафика",
               ya="снижение основной величины класса, %", yb="потеря от уровня до атаки, %",
               med="медиана", n="эпизоды: {n} троек (8 seed × 3 метода)"),
}


def load() -> Dict[Tuple[str, int], Dict[str, Dict[str, float]]]:
    out: Dict[Tuple[str, int], Dict[str, Dict[str, float]]] = {}
    for arm in ARMS:
        d = json.load(open(os.path.join(REPO, "results", f"response_eval_v2p_{arm}.json"), encoding="utf-8"))
        for r in (d["rows"] if isinstance(d, dict) else d):
            eff = r.get("measured_effect")
            pre, after = r.get("legit_pre_attack"), r.get("legit_after")
            loss = None if not pre or after is None else 1.0 - after / pre
            out.setdefault((r["run"], int(r["id"])), {})[arm] = dict(effect=eff, loss=loss)
    return {k: v for k, v in out.items() if all(a in v and v[a]["effect"] is not None and v[a]["loss"] is not None
                                                for a in ARMS)}


def p_text(p: float) -> str:
    e = int(np.floor(np.log10(p)))
    m = p / 10 ** e
    return f"p = {m:.1f}·10^{{{e}}}".replace(".", ",") if p < 0.001 else f"p = {p:.3f}".replace(".", ",")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=os.path.join(REPO, "results", "paired_v2p"))
    ap.add_argument("--lang", choices=("kk", "ru"), default="kk")
    ap.add_argument("--size", type=float, nargs=2, default=(10.5, 4.3), help="inches (print in the text: 7.2 3.6)")
    ap.add_argument("--suffix", default="", help="file name suffix, e.g. _print")
    a = ap.parse_args(argv)
    T = L[a.lang]
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    data = load()
    keys = sorted(data)
    tests = {}
    pj = os.path.join(REPO, "results", "paired_v2p.json")
    if os.path.exists(pj):
        for h in json.load(open(pj, encoding="utf-8")).get("hypotheses", []):
            tests[h.get("id") or h.get("name")] = h.get("p_holm")
    fig, axes = plt.subplots(1, 2, figsize=tuple(a.size))
    rng = np.random.default_rng(0)
    for ax, key, title, ylab in ((axes[0], "effect", T["a"], T["ya"]), (axes[1], "loss", T["b"], T["yb"])):
        vals = {arm: np.array([100.0 * data[k][arm][key] for k in keys]) for arm in ARMS}
        jit = rng.uniform(-0.12, 0.12, len(keys))
        for i in range(len(keys)):            # the same episode under the three methods
            ax.plot([0 + jit[i], 1 + jit[i], 2 + jit[i]], [vals[arm][i] for arm in ARMS], color="#bbbbbb", lw=0.4,
                    alpha=0.6, zorder=1)
        for j, arm in enumerate(ARMS):
            c = {"none": "#7f8c8d", "greedy": "#c0392b", "nsga2": "#1f618d"}[arm]
            ax.scatter(j + jit, vals[arm], s=10, color=c, alpha=0.75, zorder=2)
            m = float(np.median(vals[arm]))
            ax.hlines(m, j - 0.32, j + 0.32, color=c, lw=2.5, zorder=3)
            ax.text(j + 0.34, m, f"{m:.1f}".replace(".", ","), va="center", fontsize=8, color=c)
        ax.set_xticks(range(3))
        ax.set_xticklabels([T["names"][x] for x in ARMS], fontsize=8.5)
        ax.set_ylabel(ylab, fontsize=9)
        ax.set_title(title, fontsize=10, loc="left")
        ax.tick_params(axis="y", labelsize=8)
        ax.axhline(0.0, color="#999999", lw=0.6)
    eff = [100 * data[k][a_]["effect"] for k in keys for a_ in ARMS]
    los = [100 * data[k][a_]["loss"] for k in keys for a_ in ARMS]
    axes[0].set_ylim(min(-20.0, min(eff) - 5.0), 105)
    axes[1].set_ylim(min(-15.0, min(los) - 4.0), max(60.0, max(los) + 6.0))
    fig.text(0.01, 0.01, T["n"].format(n=len(keys)), fontsize=7.5, color="#555")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"paired_v2p{a.suffix}_{a.lang}.png")
    fig.savefig(path, dpi=200, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    print(path, "episodes", len(keys))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
