"""Time budget of DT-CATGARD in real time (for section 3.4 / 3.5 and the slides): two panels from measured data.

  а) one step of Algorithm 1 (twin, window, model, risk) by network size, 61 to 701 nodes (results/<set>/latency.json,
     in-process time, GPU), with the message deadline (50 ms) and the tick (100 ms); the same step measured on the
     live stand (CPU, the closed-loop pilot run: latency of the step without the response part);
  б) the chain of a response on the live stand, every measurement shown as a distribution (box 25-75 %, whiskers
     5-95 %, median labelled): detection -- from the attack's start to the first decision of Algorithm 1 (online-stand
     on the test runs: recorded telemetry with its recorded arrival times, 50 ms deadline; decision time = end of the
     tick + 50 ms); the step of Algorithm 1 per tick on the live stand; NSGA-II synthesis, REST call, rules visible
     in the switches' tables, attack traffic below half, recovery (≤ 10 %) -- the live paired series v2p, method
     NSGA-II (results/response_eval_v2p_nsga2.json; the last three counted from the REST call).

    python stand/scripts/time_budget_figure.py --out results/time_budget [--lang ru|kk]
        [--pilot ~/DT-CATGARD-cl/runs/stand/v2cl_pilot/p02] [--series v2p_nsga2]
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import sys
from typing import Dict, List

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
if os.path.join(REPO, "src") not in sys.path:
    sys.path.insert(0, os.path.join(REPO, "src"))

ACTING = ("template", "nsga2", "alert")
L = {
    "ru": dict(a="а) Шаг алгоритма 1 по размеру сети", b="б) Этапы ответа на живом стенде",
               nodes="узлов сети (коммутаторы × хосты)", y="время на один такт, мс", x="время, мс",
               parts={"twin": "двойник", "window": "окно", "model": "модель", "risk": "риск"},
               p95="p95 шага", deadline="срок сообщения 50 мс", tick="такт 100 мс", second="1 с",
               live="живой стенд, CPU (пилот контура): медиана и p95", gpu="GPU",
               stages=["обнаружение: от начала атаки до решения", "шаг алгоритма 1 на такте (живой стенд)",
                       "синтез политики NSGA-II", "вызов REST", "правила в таблицах коммутаторов",
                       "трафик атаки ниже половины", "восстановление (≤ 10 %)"],
               note="Ящик 25–75 %, усы 5–95 %. Три нижних этапа отсчитаны от вызова REST.", med="медиана"),
    "kk": dict(a="а) Алгоритм 1 қадамы желі өлшемі бойынша", b="б) Сынақ стендіндегі жауап кезеңдері",
               nodes="желі түйіндері (коммутаторлар × хосттар)", y="бір тактідегі уақыт, мс", x="уақыт, мс",
               parts={"twin": "цифрлық балама", "window": "терезе", "model": "модель", "risk": "тәуекел"},
               p95="қадамның p95", deadline="хабарлама мерзімі 50 мс", tick="такт 100 мс", second="1 с",
               live="сынақ стенді, CPU (контур пилоты): медиана мен p95", gpu="GPU",
               stages=["анықтау: шабуыл басталғаннан шешімге дейін", "алгоритм 1 қадамы әр тактіде (сынақ стенді)",
                       "NSGA-II саясат синтезі", "REST шақыруы", "ережелер коммутатор кестелерінде",
                       "шабуыл трафигі жартысынан төмен", "қалпына келу (≤ 10 %)"],
               note="Қорап 25–75 %, мұрттар 5–95 %. Төменгі үш кезең REST шақыруынан бастап есептелген.", med="медиана"),
}


def detection_delays(online_dir: str, runs_dir: str) -> Dict[str, object]:
    """Per episode of the test runs: decision time of the first acting decision minus the attack's logged start."""
    pos, early, missed = [], 0, 0
    for name in sorted(os.listdir(online_dir)):
        if not (name.startswith("decisions_r") and name.endswith(".csv.gz")):
            continue
        run = name[len("decisions_"):-len(".csv.gz")]
        ev = [json.loads(l) for l in open(os.path.join(runs_dir, run, "scenario.jsonl"), encoding="utf-8") if l.strip()]
        t0 = next(e["t"] for e in ev if e["event"] == "run_start")
        ends = {e["id"]: e["t"] - t0 for e in ev if e["event"] == "attack_end"}
        with gzip.open(os.path.join(online_dir, name), "rt", encoding="utf-8") as fh:
            acts = sorted((int(r["tick"]) + 1) * 0.1 + 0.05 for r in csv.DictReader(fh) if r.get("action") in ACTING)
        for e in ev:
            if e["event"] != "attack_start":
                continue
            s, en = e["t"] - t0, ends.get(e["id"], e["t"] - t0 + 60.0)
            first = next((t for t in acts if s - 1.0 <= t <= en), None)
            if first is None:
                missed += 1
            elif first <= s:
                early += 1
            else:
                pos.append(1000.0 * (first - s))
    return dict(ms=pos, early=early, missed=missed)


def pilot_steps(pilot: str) -> List[float]:
    """Step of Algorithm 1 without the response part, every armed tick of a closed-loop run (ms)."""
    out = []
    with gzip.open(os.path.join(pilot, "closed_loop_decisions.csv.gz"), "rt", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r.get("armed") not in ("1", "True"):
                continue
            try:
                tot = float(r["latency_total_ms"])
                resp = float(r["latency_response_ms"]) if r.get("latency_response_ms") not in (None, "", "nan") else 0.0
            except (TypeError, ValueError):
                continue
            if np.isfinite(tot):
                out.append(max(tot - (resp if np.isfinite(resp) else 0.0), 1e-3))
    return out


def stats(v) -> Dict[str, float]:
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], dtype=float)
    if not len(v):
        return dict(n=0)
    return dict(n=int(len(v)), median=float(np.median(v)), p25=float(np.percentile(v, 25)),
                p75=float(np.percentile(v, 75)), p5=float(np.percentile(v, 5)), p95=float(np.percentile(v, 95)),
                max=float(v.max()))


def fmt_ms(x: float) -> str:
    if x >= 1000:
        return f"{x / 1000:.2f} с".replace(".", ",")
    if x >= 10:
        return f"{x:.0f} мс"
    return f"{x:.1f} мс".replace(".", ",")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--latency", default=os.path.join(REPO, "results", "stand_v2_fig3_1", "latency.json"))
    ap.add_argument("--online", default=os.path.join(REPO, "results", "stand_v2_fig3_1", "online_stand_50ms"))
    ap.add_argument("--runs", default=os.path.join(REPO, "runs", "stand", "v2"))
    ap.add_argument("--series", default="v2p_nsga2", help="results/response_eval_<series>.json (live responses)")
    ap.add_argument("--pilot", default=os.path.expanduser("~/DT-CATGARD-cl/runs/stand/v2cl_pilot/p02"))
    ap.add_argument("--out", default=os.path.join(REPO, "results", "time_budget"))
    ap.add_argument("--lang", choices=("ru", "kk"), default="ru")
    ap.add_argument("--layout", choices=("wide", "tall"), default="wide", help="tall: panels stacked (printed text)")
    a = ap.parse_args(argv)
    T = L[a.lang]
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from dt_catgard.data.build import make_topology

    lat = json.load(open(a.latency, encoding="utf-8"))
    rows = sorted(lat["rows"], key=lambda r: r["N"])
    det = detection_delays(a.online, a.runs)
    steps = pilot_steps(a.pilot) if os.path.exists(a.pilot) else []
    resp = json.load(open(os.path.join(REPO, "results", f"response_eval_{a.series}.json"), encoding="utf-8"))
    resp = resp["rows"] if isinstance(resp, dict) else resp
    col = {k: [r.get(k) for r in resp if r.get("method") not in (None, "none")]
           for k in ("synthesis_ms", "install_ms", "visible_ms", "effect_ms", "recovery_ms")}
    chain = [det["ms"], steps, col["synthesis_ms"], col["install_ms"], col["visible_ms"], col["effect_ms"],
             col["recovery_ms"]]
    n_live = len(make_topology("fig3_1").node_names)

    # fixed placement (the long stage labels of б) and the legend of а) would make tight_layout squeeze the axes)
    if a.layout == "tall":                          # for the printed text: panels one above the other
        fig = plt.figure(figsize=(7.2, 9.8))
        ax1 = fig.add_axes([0.11, 0.68, 0.86, 0.28])
        ax2 = fig.add_axes([0.47, 0.09, 0.50, 0.40])
    else:
        fig = plt.figure(figsize=(13.0, 5.8))
        ax1 = fig.add_axes([0.065, 0.33, 0.30, 0.58])
        ax2 = fig.add_axes([0.625, 0.33, 0.35, 0.58])
    # а) step by network size (stacked means, p95 marker), the live stand (CPU) as a separate point
    colors = {"twin": "#7fb3d5", "window": "#a9cce3", "model": "#2471a3", "risk": "#1a5276"}
    x = np.arange(len(rows))
    bottom = np.zeros(len(rows))
    for part in ("twin", "window", "model", "risk"):
        v = np.array([r[part]["mean_ms"] for r in rows])
        ax1.bar(x, v, 0.6, bottom=bottom, color=colors[part], label=f"{T['parts'][part]} ({T['gpu']})")
        bottom += v
    ax1.scatter(x, [r["total"]["p95_ms"] for r in rows], marker="_", s=300, color="k", zorder=3, label=T["p95"])
    if steps:
        s0 = stats(steps)
        ax1.errorbar([-1.0], [s0["median"]], yerr=[[0.0], [s0["p95"] - s0["median"]]], fmt="o", color="#c0392b",
                     capsize=4, zorder=4, label=T["live"])
    ax1.axhline(50.0, color="#b03a2e", lw=1.0, ls="--", label=T["deadline"])
    ax1.axhline(100.0, color="#7f8c8d", lw=1.0, ls=":", label=T["tick"])
    ax1.set_yscale("log")
    ax1.set_ylim(0.05, 300.0)
    ticks = ([-1.0] if steps else []) + list(x)
    labels = ([f"{n_live}\nстенд"] if steps else []) + [f"{r['N']}\n{r['n_switches']}×{r['n_hosts']}" for r in rows]
    ax1.set_xticks(ticks)
    ax1.set_xticklabels(labels, fontsize=7.5)
    ax1.set_xlabel(T["nodes"], fontsize=9)
    ax1.set_ylabel(T["y"], fontsize=9)
    ax1.set_title(T["a"], fontsize=10, loc="left")
    ax1.tick_params(axis="y", labelsize=8)
    ax1.legend(fontsize=7, loc="upper left", bbox_to_anchor=(-0.02, -0.19 if a.layout == "tall" else -0.17), ncol=2,
               frameon=False)
    # б) chain of a response on the live stand; median and n in the label of every stage
    names = T["stages"]
    ypos = np.arange(len(names))[::-1]
    out_stats, ylabels = [], []
    for y, v, name in zip(ypos, chain, names):
        s1 = stats(v)
        out_stats.append(dict(stage=name, **s1))
        ylabels.append(name if not s1.get("n") else f"{name}\n{T['med']} {fmt_ms(s1['median'])}, n = {s1['n']}")
        if not s1.get("n"):
            continue
        ax2.hlines(y, max(s1["p5"], 0.01), s1["p95"], color="#566573", lw=1.0)
        ax2.barh(y, s1["p75"] - s1["p25"], left=s1["p25"], height=0.5, color="#aed6f1", edgecolor="#1f618d")
        ax2.vlines(s1["median"], y - 0.25, y + 0.25, color="#1f618d", lw=2.0)
    for xv, lab, c, ls in ((50.0, T["deadline"], "#b03a2e", "--"), (100.0, T["tick"], "#7f8c8d", ":"),
                           (1000.0, T["second"], "#7f8c8d", "-.")):
        ax2.axvline(xv, color=c, lw=1.0, ls=ls, label=lab)
    ax2.set_xscale("log")
    ax2.set_xlim(0.5, 20000.0)
    ax2.set_ylim(-0.6, len(names) - 0.4)
    ax2.set_yticks(ypos)
    ax2.set_yticklabels(ylabels, fontsize=7.5)
    ax2.set_xlabel(T["x"], fontsize=9)
    ax2.set_title(T["b"], fontsize=10, loc="left")
    ax2.tick_params(axis="x", labelsize=8)
    ax2.legend(fontsize=7, loc="center right", frameon=True)
    extra = (f"Обнаружение: ещё {det['early']} эпизодов с решением до записанного начала атаки, {det['missed']} без решения."
             if a.lang == "ru" else
             f"Анықтау: тағы {det['early']} эпизодта шешім шабуылдың жазылған басталуынан бұрын, {det['missed']} эпизодта шешім жоқ.")
    import textwrap
    if a.layout == "tall":
        fig.text(0.02, 0.035, "\n".join(textwrap.wrap(T["note"] + " " + extra, 120)), fontsize=7, color="#555", va="top")
    else:
        fig.text(0.625, 0.17, "\n".join(textwrap.wrap(T["note"] + " " + extra, 95)), fontsize=7, color="#555", va="top")
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"time_budget{'_print' if a.layout == 'tall' else ''}_{a.lang}.png")
    fig.savefig(path, dpi=200, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    with open(os.path.join(a.out, "time_budget.json"), "w", encoding="utf-8") as fh:
        json.dump(dict(scale=[dict(N=r["N"], switches=r["n_switches"], hosts=r["n_hosts"], mean_ms=r["total"]["mean_ms"],
                                   p95_ms=r["total"]["p95_ms"]) for r in rows], device=lat.get("device"),
                       live_step=stats(steps), live_nodes=n_live, chain=out_stats,
                       detection_early=det["early"], detection_missed=det["missed"],
                       sources=dict(latency=a.latency, online=a.online, series=a.series, pilot=a.pilot)),
                  fh, ensure_ascii=False, indent=1)
    print(path)
    for s in out_stats:
        print(f"  {s['stage']}: " + (f"median {s['median']:.1f} ms, p95 {s['p95']:.1f} ms, n = {s['n']}" if s.get("n") else "no data"))
    print(f"  detection: {det['early']} decisions up to 1 s before the logged start, {det['missed']} episodes without one")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
