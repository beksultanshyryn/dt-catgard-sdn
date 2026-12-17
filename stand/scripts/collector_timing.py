"""Real-time freshness of the twin with the previous and the current collector, on the same raw
recordings (stand/scripts/collector_timing.sh replays them). Run from the repository root with the
venv active:

    python stand/scripts/collector_timing.py runs/stand/s2 [--out results/collector_timing_s2.md]

Telemetry variants of a run (those that exist are used):
  live   run.jsonl            what the live collector delivered while the run was recorded
  old    run_timed_old.jsonl  replay reproducing the live timing (a snapshot reaches the collector when
                              the Ryu app sent it and waits while the collector is busy; processing
                              times measured on this machine) with the previous collector
  new    run_timed_new.jsonl  the same with the current collector
  ryu    run_replay.jsonl     ideal replay (a collector without processing time): only the Ryu app's
                              own lateness remains
Each goes through the twin with configs/stand.yaml (real time: a message counts for its tick if it
arrives within twin.deadline_ms after the tick ends; a later one counts in the tick in which it
arrives, with its older measurement time). Reported per class: the share of ticks with Freshness
below twin.freshness_min (an automatic response would be blocked), the share of messages later than
the deadline and the message delay after the end of the tick; per run the share for the attack
ticks. From timing_new.jsonl (and timing_old.jsonl if present): the collector's time per snapshot
against the number of rules in it. Only ticks after the warm-up count (as in the data sets); runs
whose offline check is FAIL are left out, like in the data sets (--all keeps them). The "old" and
"new" replays must have been made on the same machine under the same conditions.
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
VARIANTS = (("live", "run.jsonl", "живой сборщик (запись прогона)"),
            ("old", "run_timed_old.jsonl", "прежний сборщик, пересчёт с хронометражем"),
            ("new", "run_timed_new.jsonl", "новый сборщик, пересчёт с хронометражем"),
            ("ryu", "run_replay.jsonl", "сборщик без затрат времени: опоздания только Ryu"))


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
        for line in fh:
            e = json.loads(line)
            if e.get("event") == "run_start" and e.get("topology"):
                return e["topology"]
    return default


def verdict(run, name):
    p = os.path.join(run, name)
    if not os.path.exists(p):
        return None
    with open(p) as fh:
        return json.load(fh).get("verdict")


def warmup_end(run):
    with open(os.path.join(run, "scenario.jsonl")) as fh:
        for line in fh:
            e = json.loads(line)
            if e.get("event") == "warmup_end":
                return float(e["t"])
    return None


def message_delays(path, t_warm):
    """Delay (s) of every message after the end of its tick (grid timestamp), ticks after the warm-up."""
    out = []
    with open(path) as fh:
        for line in fh:
            if not line.strip():
                continue
            d = json.loads(line)
            ts = float(d["timestamp"])
            if t_warm is None or ts > t_warm:
                out.append(float(d["received_at"]) - ts)
    return np.asarray(out, float)


def timing_rows(path):
    rows = []
    with open(path) as fh:
        head = json.loads(fh.readline())
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return head, rows


def pct(b, n):
    return "%.1f %%" % (100.0 * b / n) if n else "—"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("paths", nargs="+", help="series directories (runs/stand/s2) or run directories")
    ap.add_argument("--topology", default="fig3_1", help="if the scenario log does not name it")
    ap.add_argument("--config", default="configs/stand.yaml", help="twin settings of the real-time variants")
    ap.add_argument("--check-name", default="check_stand_offline_replay.json")
    ap.add_argument("--all", action="store_true", help="also the runs whose offline check is FAIL")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    cfg = load_config(os.path.join(REPO, args.config) if not os.path.isabs(args.config) else args.config)
    fmin, kappa, deadline = cfg.twin.freshness_min, cfg.twin.kappa_s, cfg.twin.deadline_ms / 1000.0
    runs = run_dirs(args.paths)
    used, skipped = [], []
    for r in runs:
        v = verdict(r, args.check_name)
        (skipped if (v == "FAIL" and not args.all) else used).append(r)
    counts = {v: {c: [0, 0] for c in CLASSES} for v, _, _ in VARIANTS}
    delays = {v: [] for v, _, _ in VARIANTS}
    per_run = []
    timing = {"old": [], "new": []}
    have = {v: 0 for v, _, _ in VARIANTS}
    for r in used:
        topo = topology_of(r, args.topology)
        t_warm = warmup_end(r)
        row = {"run": os.path.basename(r)}
        for name, fname, _ in VARIANTS:
            path = os.path.join(r, fname)
            if not os.path.exists(path):
                continue
            have[name] += 1
            ds = build_from_recording(cfg, path, os.path.join(r, "scenario.jsonl"), topology=topo, log=lambda *_: None)
            below = ds.freshness.astype(float) < fmin
            lab = ds.labels
            for k, c in enumerate(CLASSES):
                m = lab == k
                counts[name][c][0] += int(m.sum())
                counts[name][c][1] += int((below & m).sum())
            att = lab > 0
            row[name] = (int(att.sum()), int((below & att).sum()))
            delays[name].append(message_delays(path, t_warm))
        for name in ("old", "new"):
            p = os.path.join(r, "timing_%s.jsonl" % name)
            if os.path.exists(p):
                timing[name].append(timing_rows(p))
        per_run.append(row)

    lag = kappa * math.log(1.0 / fmin)
    names = [(n, f, d) for n, f, d in VARIANTS if have[n]]
    lines = ["# Актуальность двойника в реальном времени: прежний и новый сборщик", ""]
    lines.append("Серии: %s. Прогонов: %d%s. Двойник с `%s`: сообщение такта засчитывается, если пришло не позже "
                 "%.0f мс после конца такта; κ = %.3g с, порог Freshness %.2g (ниже — автоматика заблокирована, "
                 "когда последнее принятое измерение старше %.0f мс). Такты после прогрева."
                 % (", ".join(args.paths), len(used),
                    "" if not skipped else " (без %d с вердиктом офлайн-проверки FAIL: %s)"
                    % (len(skipped), ", ".join(os.path.basename(r) for r in skipped)),
                    args.config, deadline * 1000, kappa, fmin, lag * 1000))
    lines.append("")
    lines.append("## Доля тактов с Freshness ниже порога")
    lines.append("")
    lines.append("| Класс | " + " | ".join("%s (%d прогонов)" % (n, have[n]) for n, _, _ in names) + " |")
    lines.append("|---|" + "---|" * len(names))
    for c in list(CLASSES) + ["все атаки"]:
        cells = []
        for n, _, _ in names:
            if c == "все атаки":
                tot = sum(counts[n][x][0] for x in CLASSES[1:])
                b = sum(counts[n][x][1] for x in CLASSES[1:])
                cells.append("**%s** (%d из %d)" % (pct(b, tot), b, tot) if tot else "—")
            else:
                tot, b = counts[n][c]
                cells.append(pct(b, tot))
        lines.append("| %s | %s |" % (SHORT.get(c, c), " | ".join(cells)))
    lines.append("")
    for n, _, d in names:
        lines.append("- **%s** — %s." % (n, d))
    lines.append("")
    lines.append("## Задержка сообщений после конца такта")
    lines.append("")
    lines.append("| Вариант | сообщений | позже %.0f мс | медиана, мс | 99-й перцентиль, мс | максимум, мс |" % (deadline * 1000))
    lines.append("|---|---|---|---|---|---|")
    for n, _, _ in names:
        x = np.concatenate(delays[n]) if delays[n] else np.zeros(0)
        if not len(x):
            continue
        lines.append("| %s | %d | %s | %.0f | %.0f | %.0f |" % (
            n, len(x), pct(int((x > deadline).sum()), len(x)), 1000 * np.median(x), 1000 * np.percentile(x, 99),
            1000 * x.max()))
    lines.append("")
    for n in ("old", "new"):
        if not timing[n]:
            continue
        rows = [x for _, rs in timing[n] for x in rs if not x.get("skipped")]
        if not rows:
            continue
        busy = np.array([x["parse_s"] + x["message_s"] + x["finish_s"] + x.get("raw_s", 0.0) for x in rows])
        msg = np.array([x["parse_s"] + x["message_s"] for x in rows])
        nfl = np.array([x["flows"] for x in rows], float)
        wait = np.array([x["start"] - x["arrival"] for x in rows])
        head = timing[n][0][0]
        lines.append("## Время сборщика на снимок (%s: JSON %s, GC %s)" % (
            n, head.get("json"), head.get("gc_thresholds")))
        lines.append("")
        lines.append("| Правил в снимке | снимков | разбор + сообщение, мс (медиана / 99 %) | всего на снимок, мс "
                     "(медиана / 99 % / макс.) | ожидание в очереди, мс (медиана / 99 %) |")
        lines.append("|---|---|---|---|---|")
        edges = [0, 1, 1000, 2000, 4000, 8000, 16000, float("inf")]
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (nfl >= lo) & (nfl < hi)
            if not m.any():
                continue
            label = "0" if hi == 1 else ("%d–%s" % (lo, "" if math.isinf(hi) else int(hi - 1)) if not math.isinf(hi)
                                         else "%d и больше" % lo)
            lines.append("| %s | %d | %.1f / %.1f | %.1f / %.1f / %.1f | %.1f / %.1f |" % (
                label, int(m.sum()), 1000 * np.median(msg[m]), 1000 * np.percentile(msg[m], 99),
                1000 * np.median(busy[m]), 1000 * np.percentile(busy[m], 99), 1000 * busy[m].max(),
                1000 * np.median(wait[m]), 1000 * np.percentile(wait[m], 99)))
        tot = nfl.sum()
        if tot > 0:
            lines.append("")
            lines.append("В среднем %.2f мкс на правило (всё время сборщика на снимки с таблицами / число правил в них)." % (
                1e6 * busy[nfl > 0].sum() / tot))
        lines.append("")
    lines.append("## По прогонам (такты атак с Freshness ниже порога)")
    lines.append("")
    lines.append("| Прогон | " + " | ".join(n for n, _, _ in names) + " |")
    lines.append("|---|" + "---|" * len(names))
    for row in per_run:
        cells = []
        for n, _, _ in names:
            x = row.get(n)
            cells.append(pct(x[1], x[0]) if x else "—")
        lines.append("| %s | %s |" % (row["run"], " | ".join(cells)))
    text = "\n".join(lines) + "\n"
    print(text)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
