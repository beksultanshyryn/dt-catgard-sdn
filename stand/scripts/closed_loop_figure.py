"""Figures of the closed-loop series v2cl (section 3.5) from the output of closed_loop_eval.py (no replay):

  1. <out>/closed_loop_timeline_<lang>.png -- one episode per class, the same attack (same seed and episode) with
     the policies installed by the loop (inst) and with the same loop installing nothing (dry): the class's primary
     quantity in % of the dry arm's median level during the episode, over the time from the attack's start, with
     the loop's installs, releases and rollbacks. Without --episodes the episode of every class whose reduction is
     the class median (a representative episode, not the best one);
  2. <out>/closed_loop_reduction_<lang>.png -- the reduction of the primary quantity over the whole episode
     (1 − inst / dry) of every episode pair, by class, with the class medians.

    python stand/scripts/closed_loop_figure.py results/closed_loop_v2cl.json --out results/closed_loop_v2cl \
        [--lang ru|kk] [--episodes r601:3 r604:2 ...]

With --run <run directory> instead (one closed-loop run, e.g. the pilot or a demonstration): every episode of the
run with the class's primary quantity in its own units, the legitimate throughput and the loop's actions, from the
run's snapshots (replayed as in closed_loop_eval.py) -> <out>/<run>_episodes_<lang>.png.
"""
from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List, Optional

import numpy as np

CLASSES = ("DDoS", "FlowTableSaturation", "ControlPlaneFlood", "PolicyViolation")
LABELS = {
    "ru": dict(cls={"DDoS": "DDoS: трафик атаки, доставленный жертве",
                    "FlowTableSaturation": "переполнение таблиц: Packet-In коммутаторов атакующих",
                    "ControlPlaneFlood": "флуд контроллера: Packet-In коммутаторов атакующих",
                    "PolicyViolation": "нарушение политики: трафик через неутверждённые правила"},
               short={"DDoS": "DDoS", "FlowTableSaturation": "переполнение\nтаблиц",
                      "ControlPlaneFlood": "флуд\nконтроллера", "PolicyViolation": "нарушение\nполитики"},
               y="% от уровня без установки", x="время от начала атаки, с", inst="контур ставит политики",
               dry="тот же контур без установки", install="политика установлена", release="политика снята",
               rollback="откат", attack="атака", red="снижение за эпизод", episode="эпизод",
               y2="снижение основной величины за эпизод, %", median="медиана",
               unit={"DDoS": "пакетов/с к жертве", "FlowTableSaturation": "Packet-In, 1/с",
                     "ControlPlaneFlood": "Packet-In, 1/с", "PolicyViolation": "пакетов/с через правила"},
               legit="легитимный трафик, Мбит/с", primary="основная величина класса"),
    "kk": dict(cls={"DDoS": "DDoS: жәбірленушіге жеткізілген шабуыл трафигі",
                    "FlowTableSaturation": "ағындар кестелерінің қанығуы: шабуылдаушы коммутаторлардың Packet-In",
                    "ControlPlaneFlood": "басқару жазықтығына флуд: шабуылдаушы коммутаторлардың Packet-In",
                    "PolicyViolation": "саясатты бұзу: бекітілмеген ережелер арқылы трафик"},
               short={"DDoS": "DDoS", "FlowTableSaturation": "кестелердің\nқанығуы",
                      "ControlPlaneFlood": "басқару\nжазықтығына флуд", "PolicyViolation": "саясатты\nбұзу"},
               y="орнатусыз деңгейден %", x="шабуыл басталғаннан бергі уақыт, с", inst="контур саясаттарды орнатады",
               dry="орнатусыз сол контур", install="саясат орнатылды", release="саясат алынды",
               rollback="кері қайтару", attack="шабуыл", red="эпизод бойынша төмендеу", episode="эпизод",
               y2="эпизод бойынша негізгі шаманың төмендеуі, %", median="медиана",
               unit={"DDoS": "жәбірленушіге пакет/с", "FlowTableSaturation": "Packet-In, 1/с",
                     "ControlPlaneFlood": "Packet-In, 1/с", "PolicyViolation": "ережелер арқылы пакет/с"},
               legit="заңды трафик, Мбит/с", primary="сыныптың негізгі шамасы"),
}


def pick(episodes: List[Dict], want: Optional[List[str]]) -> List[Dict]:
    if want:
        key = {f"{e['run']}:{e['id']}": e for e in episodes}
        return [key[w] for w in want if w in key]
    out = []
    for cls in CLASSES:
        sub = [e for e in episodes if e["cls"] == cls and e.get("reduction") is not None and e.get("series")]
        if not sub:
            continue
        med = float(np.median([e["reduction"] for e in sub]))
        out.append(min(sub, key=lambda e: (abs(e["reduction"] - med), e["run"], e["id"])))
    return out


def timeline(eps: List[Dict], path: str, lang: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    L = LABELS[lang]
    n = len(eps)
    cols = 2 if n > 1 else 1
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 3.0 * rows), squeeze=False)
    for ax, e in zip(axes.flat, eps):
        dur = float(e["duration_s"])
        dry = [s for s in e["series"]["dry"] if s[1] is not None]
        inst = [s for s in e["series"]["inst"] if s[1] is not None]
        level = np.median([s[1] for s in dry if 0.0 <= s[0] <= dur]) if dry else 0.0
        scale = 100.0 / level if level > 0 else np.nan
        ax.axvspan(0.0, dur, color="#f5b7b1", alpha=0.35, lw=0, label=L["attack"])
        ax.plot([s[0] for s in dry], [s[1] * scale for s in dry], color="#7f8c8d", lw=1.2, ls="--", label=L["dry"])
        ax.plot([s[0] for s in inst], [s[1] * scale for s in inst], color="#1f618d", lw=1.4, label=L["inst"])
        marks = e.get("marks_inst") or {}
        for k, c, ls in (("install", "#1e8449", ":"), ("release", "#555555", "-."), ("rollback", "#b03a2e", ":")):
            for j, x in enumerate(marks.get(k, [])):
                ax.axvline(x, color=c, lw=0.9, ls=ls, label=L[k] if j == 0 else None)
        ax.set_xlim(-3.5, dur + 5.0)
        top = max([100.0] + [s[1] * scale for s in dry + inst if np.isfinite(s[1] * scale)])
        ax.set_ylim(0.0, min(top * 1.08, 400.0))
        red = e.get("reduction")
        ep = f"{e['id']}-{L['episode']}" if lang == "kk" else f"{L['episode']} {e['id']}"
        ax.set_title(f"{L['cls'][e['cls']]}\n{e['run']}, {ep} ({e.get('kind')})"
                     + ("" if red is None else f"; {L['red']} {100 * red:.0f} %"), fontsize=8)
        ax.set_xlabel(L["x"], fontsize=8)
        ax.set_ylabel(L["y"], fontsize=8)
        ax.tick_params(labelsize=7)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    h, lab = [], []
    for ax in axes.flat:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in lab:
                h.append(hh)
                lab.append(ll)
    fig.legend(h, lab, loc="lower center", ncol=min(len(lab), 6), fontsize=7, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def reduction(episodes: List[Dict], path: str, lang: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    L = LABELS[lang]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    rng = np.random.default_rng(0)                  # horizontal jitter of the points only
    xs, labels = [], []
    for i, cls in enumerate(CLASSES):
        v = np.array([100.0 * e["reduction"] for e in episodes if e["cls"] == cls and e.get("reduction") is not None])
        if not len(v):
            continue
        xs.append(i)
        labels.append(f"{L['short'][cls]}\n(n = {len(v)})")
        ax.scatter(i + rng.uniform(-0.18, 0.18, len(v)), np.clip(v, -100.0, 100.0), s=14, color="#1f618d", alpha=0.75)
        ax.hlines(np.median(v), i - 0.3, i + 0.3, color="#b03a2e", lw=2, label=L["median"] if i == 0 else None)
    ax.axhline(0.0, color="#7f8c8d", lw=0.8)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel(L["y2"], fontsize=8)
    ax.set_ylim(-105.0, 105.0)
    ax.tick_params(axis="y", labelsize=7)
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def run_figure(run_dir: str, out: str, lang: str) -> str:
    """Every episode of one closed-loop run: primary quantity (own units), legitimate throughput, loop actions."""
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import closed_loop_eval as CE
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    L = LABELS[lang]
    meas = CE.replay_measures(run_dir)
    lg = CE.loop_logs(run_dir)
    name = os.path.basename(run_dir.rstrip("/"))
    ids = sorted(meas)
    cols = 2 if len(ids) > 1 else 1
    rows = int(np.ceil(len(ids) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5.4 * cols, 2.9 * rows), squeeze=False)
    for ax, i in zip(axes.flat, ids):
        e = meas[i]["ep"]
        t_s, t_e = e["t"], e["t_end"]
        sm = [x for x in meas[i]["samples"]]
        ax.axvspan(0.0, t_e - t_s, color="#f5b7b1", alpha=0.35, lw=0, label=L["attack"])
        ax.plot([x[0] - t_s for x in sm], [np.nan if x[1] is None else x[1] for x in sm], color="#1f618d", lw=1.4,
                label=L["primary"])
        ax.set_ylabel(L["unit"][e["class"]], fontsize=8)
        ax2 = ax.twinx()
        ax2.plot([x[0] - t_s for x in sm], [np.nan if x[2] is None else x[2] for x in sm], color="#27ae60", lw=1.0,
                 ls="--", label=L["legit"])
        ax2.set_ylabel(L["legit"], fontsize=8)
        ax2.tick_params(labelsize=7)
        a, b = t_s - CE.LEAD_S, t_e + CE.TAIL_S
        for k, src, c, ls in (("install", "installs", "#1e8449", ":"), ("release", "releases_t", "#555555", "-."),
                              ("rollback", "rollbacks_t", "#b03a2e", ":")):
            for j, x in enumerate(t for t in lg[src] if a <= t <= b):
                ax.axvline(x - t_s, color=c, lw=0.9, ls=ls, label=L[k] if j == 0 else None)
        ax.set_xlim(-3.5, t_e - t_s + 5.0)
        ax.set_ylim(bottom=0.0)
        ep = f"{i}-{L['episode']}" if lang == "kk" else f"{L['episode']} {i}"
        ax.set_title(f"{name}, {ep}: {L['cls'][e['class']].split(':')[0]} ({(e.get('params') or {}).get('kind')})",
                     fontsize=8)
        ax.set_xlabel(L["x"], fontsize=8)
        ax.tick_params(labelsize=7)
    for ax in list(axes.flat)[len(ids):]:
        ax.axis("off")
    h, lab = [], []
    for ax in fig.axes:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in lab:
                h.append(hh)
                lab.append(ll)
    fig.legend(h, lab, loc="lower center", ncol=min(len(lab), 6), fontsize=7, frameon=False)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, f"{name}_episodes_{lang}.png")
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("eval_json", nargs="?", default=None, help="output of closed_loop_eval.py (results/closed_loop_v2cl.json)")
    ap.add_argument("--run", default=None, help="one closed-loop run directory instead (pilot, demonstration)")
    ap.add_argument("--out", default="results/closed_loop_v2cl")
    ap.add_argument("--lang", choices=("ru", "kk"), default="ru")
    ap.add_argument("--episodes", nargs="*", default=None, help="run:id of the episodes of figure 1")
    a = ap.parse_args(argv)
    if a.run:
        print(run_figure(a.run, a.out, a.lang))
        return 0
    data = json.load(open(a.eval_json, encoding="utf-8"))
    eps = data["episodes"]
    os.makedirs(a.out, exist_ok=True)
    chosen = pick(eps, a.episodes)
    if chosen:
        timeline(chosen, os.path.join(a.out, f"closed_loop_timeline_{a.lang}.png"), a.lang)
    reduction(eps, os.path.join(a.out, f"closed_loop_reduction_{a.lang}.png"), a.lang)
    print("episodes of figure 1:", ", ".join(f"{e['run']}:{e['id']} {e['cls']} ({100 * e['reduction']:.0f} %)"
                                              for e in chosen if e.get("reduction") is not None))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
