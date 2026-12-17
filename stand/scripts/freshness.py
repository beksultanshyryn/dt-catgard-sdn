"""How often the twin's freshness (2.3) is below the operational limit, i.e. how often an automatic
response would be blocked (Freshness < twin.freshness_min), per class of the scenario, over the runs
of a series. Run from the repository root with the venv active (no root needed):

    python stand/scripts/freshness.py runs/stand/s2 [runs/stand/s3 ...] [--out results/freshness_s2.md]

Freshness_t = exp(-max(0, t - t_last) / κ): t is the end of tick t, t_last the measurement time of the
last message the twin accepted (twin/twin.py). With the grid timestamps of the stand a message measures
the end of its own tick, so freshness falls below the limit once the newest accepted measurement is
older than κ·ln(1/limit).

Three twins per run, each with the configuration it is used with:
  live     run.jsonl (what the live collector delivered) with configs/stand.yaml: real time, the
           twin waits 50 ms after the end of a tick; a later message is used at the tick in which it
           arrives, with its own (older) measurement time;
  ryu      run_replay.jsonl of the ideal replay (REPLAY_TIMING=ideal: a collector without processing
           time, the message arrives when the Ryu app sent it) with configs/stand.yaml: the same 50 ms,
           only the Ryu app's lateness counts;
  offline  run_replay.jsonl with configs/stand_offline.yaml (the twin waits 2 s; the setting of the
           data sets and of every detector result): here freshness only falls for ticks without any
           message, because a message that arrives within 2 s still counts for its own tick.
Only the ticks after the warm-up count (as in the data sets). Runs whose offline check is FAIL
(check_stand_offline_replay.json) are left out, like in the data sets; --all keeps them.
Writes a Markdown report (--out) and prints it.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
if os.path.join(REPO, "src") not in sys.path:
    sys.path.insert(0, os.path.join(REPO, "src"))

from dt_catgard.config import load_config  # noqa: E402
from dt_catgard.data.stand import build_from_recording  # noqa: E402
from dt_catgard.schema import CLASSES  # noqa: E402

SHORT = {"Normal": "норма", "DDoS": "DDoS", "FlowTableSaturation": "переполнение таблиц",
         "ControlPlaneFlood": "флуд плоскости управления", "PolicyViolation": "нарушение политики"}
VARIANTS = (("live", "run.jsonl", "configs/stand.yaml"),
            ("ryu", "run_replay.jsonl", "configs/stand.yaml"),
            ("offline", "run_replay.jsonl", "configs/stand_offline.yaml"))


def run_dirs(paths):
    out = []
    for p in paths:
        if os.path.exists(os.path.join(p, "scenario.jsonl")):
            out.append(p.rstrip("/"))
        else:
            out += sorted((os.path.dirname(s) for s in glob.glob(os.path.join(p, "*", "scenario.jsonl"))),
                          key=lambda d: (len(os.path.basename(d)), os.path.basename(d)))
    return out


def topology_of(run, default):
    with open(os.path.join(run, "scenario.jsonl")) as fh:
        for l in fh:
            e = json.loads(l)
            if e.get("event") == "run_start" and e.get("topology"):
                return e["topology"]
    return default


def verdict(run, name):
    p = os.path.join(run, name)
    if not os.path.exists(p):
        return None
    with open(p) as fh:
        return json.load(fh).get("verdict")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("paths", nargs="+", help="series directories (runs/stand/s2) or run directories")
    ap.add_argument("--topology", default="fig3_1", help="if the scenario log does not name it")
    ap.add_argument("--check-name", default="check_stand_offline_replay.json")
    ap.add_argument("--all", action="store_true", help="also the runs whose offline check is FAIL")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    cfgs = {c: load_config(os.path.join(REPO, c)) for _, _, c in VARIANTS}
    lim = {c: (cfg.twin.kappa_s, cfg.twin.freshness_min, cfg.twin.deadline_ms) for c, cfg in cfgs.items()}
    runs = run_dirs(args.paths)
    used, skipped = [], []
    for r in runs:
        v = verdict(r, args.check_name)
        (skipped if (v == "FAIL" and not args.all) else used).append((r, v))
    # counts[variant][class] = [ticks, below]; per run: attack ticks, below
    counts = {v: {c: [0, 0] for c in CLASSES} for v, _, _ in VARIANTS}
    fres = {v: {c: [] for c in CLASSES} for v, _, _ in VARIANTS}
    per_run = []
    for r, v in used:
        topo = topology_of(r, args.topology)
        row = [os.path.basename(r), v or "-"]
        for name, tel, conf in VARIANTS:
            path = os.path.join(r, tel)
            if not os.path.exists(path):
                row.append(None)
                continue
            ds = build_from_recording(cfgs[conf], path, os.path.join(r, "scenario.jsonl"), topology=topo,
                                      log=lambda *_: None)
            f = ds.freshness.astype(float)
            below = f < cfgs[conf].twin.freshness_min
            lab = ds.labels
            for k, c in enumerate(CLASSES):
                m = lab == k
                counts[name][c][0] += int(m.sum())
                counts[name][c][1] += int((below & m).sum())
                fres[name][c].append(f[m])
            att = lab > 0
            row.append((int(att.sum()), int((below & att).sum())))
        per_run.append(row)
    kappa, fmin, _ = lim["configs/stand.yaml"]
    lag = kappa * math.log(1.0 / fmin)
    lines = ["# Freshness ниже порога: доля тактов, в которых автоматика была бы заблокирована", ""]
    lines.append("Серии: %s. Прогонов: %d%s." % (", ".join(args.paths), len(used),
                 "" if not skipped else " (без %d с вердиктом офлайн-проверки FAIL: %s)" % (
                     len(skipped), ", ".join(os.path.basename(r) for r, _ in skipped))))
    lines.append("")
    lines.append("κ = %.3g с (`twin.kappa_s`), порог Freshness %.2g (`twin.freshness_min`), обе величины — "
                 "допущения конфигурации (ASSUMPTION; в диссертации значений нет). Freshness ниже порога, когда "
                 "последнее принятое измерение старше κ·ln(1/порог) = %.0f мс, то есть с %d-го такта подряд без "
                 "принятого сообщения." % (kappa, fmin, lag * 1000, int(math.floor(lag / 0.1)) + 1))
    lines.append("")
    desc = {"live": "реальное время: живой сборщик, двойник ждёт %g мс" % lim["configs/stand.yaml"][2],
            "ryu": "те же %g мс, сборщик без затрат времени (идеальный пересчёт): опоздания только Ryu"
                   % lim["configs/stand.yaml"][2],
            "offline": "офлайн-оценка: двойник ждёт %g мс (наборы данных и все результаты детектора)"
                       % lim["configs/stand_offline.yaml"][2]}
    lines.append("| Класс | " + " | ".join("%s: тактов ниже порога" % n for n, _, _ in VARIANTS) + " |")
    lines.append("|---|" + "---|" * len(VARIANTS))
    for c in list(CLASSES) + ["все атаки"]:
        cells = []
        for name, _, _ in VARIANTS:
            if c == "все атаки":
                n = sum(counts[name][x][0] for x in CLASSES[1:])
                b = sum(counts[name][x][1] for x in CLASSES[1:])
            else:
                n, b = counts[name][c]
            cells.append("%d из %d (%.1f %%)" % (b, n, 100.0 * b / n) if n else "—")
        lines.append("| %s | %s |" % (SHORT.get(c, c), " | ".join(cells)))
    lines.append("")
    for name, _, _ in VARIANTS:
        lines.append("- **%s** — %s." % (name, desc[name]))
    lines.append("")
    lines.append("Медиана Freshness по классам: " + "; ".join(
        "%s — %s" % (name, ", ".join("%s %.2f" % (SHORT.get(c, c), float(np.median(np.concatenate(fres[name][c]))))
                                    for c in CLASSES if fres[name][c] and sum(map(len, fres[name][c]))))
        for name, _, _ in VARIANTS) + ".")
    lines.append("")
    lines.append("По прогонам (такты атак ниже порога: live / ryu / offline):")
    lines.append("")
    lines.append("| Прогон | офлайн-проверка | live | ryu | offline |")
    lines.append("|---|---|---|---|---|")
    for row in per_run:
        cells = ["%.0f %%" % (100.0 * b / n) if x is not None and n else "—" for x in row[2:]
                 for n, b in [x if x is not None else (0, 0)]]
        lines.append("| %s | %s | %s |" % (row[0], row[1], " | ".join(cells)))
    text = "\n".join(lines) + "\n"
    print(text)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
