"""Where the ticks without a timely snapshot come from, per run and per class of the scenario: for every point
of the 100 ms grid after the warm-up, did the Ryu app send a snapshot, and when?

  on time   recorded, sent by the Ryu app (collected_at) within --deadline-ms after the end of the tick
  late      recorded, sent later than that
  lost      the Ryu app sent it, the collector did not record it: a gap in the snapshot sequence numbers
            (seq), i.e. datagrams dropped (socket buffer full while the collector was busy) or a snapshot that
            could not be reassembled
  skipped   the Ryu app sent no snapshot for this grid point: its loop was still busy when the point came
            (dtcg_ryu.py skips overrun grid points) or the round did not start

This splits the "only Ryu" share of collector_timing.py / freshness.py (a collector without processing time)
into what the controller did (late, skipped) and what was lost on the way to the recording (lost). Reads only
snapshots.jsonl.gz (the head of each line) and scenario.jsonl. Run from the repository root with the venv
active (no root needed):

    python stand/scripts/snapshot_gaps.py runs/stand/s2 [runs/stand/s4 ...] [--out results/snapshot_gaps_s2.md]
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
if os.path.join(REPO, "src") not in sys.path:
    sys.path.insert(0, os.path.join(REPO, "src"))

from dt_catgard.schema import CLASSES  # noqa: E402

SHORT = {"Normal": "норма", "DDoS": "DDoS", "FlowTableSaturation": "переполнение таблиц",
         "ControlPlaneFlood": "флуд плоскости управления", "PolicyViolation": "нарушение политики"}
STATUS = ("on time", "late", "lost", "skipped")
_HEAD = re.compile(r'"seq":(\d+),"tick":(\d+),"timestamp":([-\d.eE+]+)')
_COLL = re.compile(r'"collected_at":([-\d.eE+]+)')


def run_dirs(paths):
    out = []
    for p in paths:
        if os.path.exists(os.path.join(p, "snapshots.jsonl.gz")):
            out.append(p.rstrip("/"))
        else:
            out += sorted((os.path.dirname(s) for s in glob.glob(os.path.join(p, "*", "snapshots.jsonl.gz"))),
                          key=lambda d: (len(os.path.basename(d)), os.path.basename(d)))
    return out


def snapshot_heads(path):
    """(seq, grid index, timestamp, collected_at) of every recorded snapshot."""
    out = []
    with gzip.open(path, "rt") as fh:
        for line in fh:
            head = line[:600]
            m, c = _HEAD.search(head), _COLL.search(head)
            if m is None or c is None:          # unusual layout: parse the whole line
                s = json.loads(line)["snapshot"]
                out.append((int(s["seq"]), int(s["tick"]), float(s["timestamp"]), float(s.get("collected_at") or "nan")))
                continue
            out.append((int(m.group(1)), int(m.group(2)), float(m.group(3)), float(c.group(1))))
    return out


def scenario(path):
    t0 = warm = None
    open_, intervals = {}, []
    with open(path) as fh:
        events = [json.loads(line) for line in fh if line.strip()]
    for ev in sorted(events, key=lambda e: e["t"]):
        if ev["event"] == "run_start" and t0 is None:
            t0 = ev["t"]
        elif ev["event"] == "warmup_end" and warm is None:
            warm = ev["t"]
        elif ev["event"] == "attack_start":
            open_[ev.get("id", ev["class"])] = ev
        elif ev["event"] == "attack_end":
            st = open_.pop(ev.get("id", ev["class"]), None)
            if st is not None:
                intervals.append((st["t"], ev["t"], st["class"]))
    return t0, warm, intervals


def analyse(run, deadline_s, tick_s=0.1):
    heads = snapshot_heads(os.path.join(run, "snapshots.jsonl.gz"))
    t0, warm, intervals = scenario(os.path.join(run, "scenario.jsonl"))
    if not heads or warm is None:
        return None
    heads.sort()
    by_tick = {}
    for seq, k, ts, coll in heads:
        by_tick.setdefault(k, (seq, coll))
    k_first = int(np.ceil(warm / tick_s - 1e-9))
    k_last = max(k for _, k, _, _ in heads)
    ks = np.arange(k_first, k_last + 1)
    status = np.full(len(ks), 3, dtype=np.int8)               # skipped unless shown otherwise
    for i, k in enumerate(ks):
        got = by_tick.get(int(k))
        if got is not None:
            status[i] = 1 if got[1] - k * tick_s > deadline_s else 0
    # lost: between two recorded snapshots, (seq gap) of the missing grid points were sent and not recorded
    rec = sorted(by_tick.items())
    pos = {int(k): i for i, k in enumerate(ks)}
    for (ka, (sa, _)), (kb, (sb, _)) in zip(rec[:-1], rec[1:]):
        lost = sb - sa - 1
        if lost <= 0:
            continue
        gaps = [k for k in range(ka + 1, kb) if k in pos]
        for k in gaps[:lost]:                 # which of the missing points were the lost ones is unknown;
            status[pos[k]] = 2                # their number is known, and only that is counted
    labels = np.zeros(len(ks), dtype=np.int64)
    tend = ks * tick_s
    for a, b, cls in intervals:
        labels[(tend >= a) & (tend < b)] = CLASSES.index(cls)
    counts = np.zeros((len(CLASSES), len(STATUS)), dtype=np.int64)
    np.add.at(counts, (labels, status), 1)
    seqs = [s for s, _, _, _ in heads]
    return dict(run=os.path.basename(run), counts=counts, n=len(heads),
                seq_lost=(max(seqs) - min(seqs) + 1) - len(set(seqs)))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("paths", nargs="+", help="series directories (runs/stand/s2) or run directories")
    ap.add_argument("--deadline-ms", type=float, default=50.0, help="the twin's deadline after the end of a tick")
    ap.add_argument("--jobs", type=int, default=min(8, max(1, (os.cpu_count() or 2) // 2)))
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    runs = run_dirs(args.paths)
    if not runs:
        print("no raw recording (snapshots.jsonl.gz) under", " ".join(args.paths))
        return 1
    deadline = args.deadline_ms / 1000.0
    if args.jobs > 1 and len(runs) > 1:
        import functools
        import multiprocessing
        with multiprocessing.Pool(min(args.jobs, len(runs))) as pool:
            res = pool.map(functools.partial(analyse, deadline_s=deadline), runs)
    else:
        res = [analyse(r, deadline) for r in runs]
    res = [r for r in res if r is not None]
    tot = sum(r["counts"] for r in res)
    lines = ["# Такты без вовремя отправленного снимка: Ryu или путь до записи", ""]
    lines.append("Серии: %s; прогонов: %d. Точки сетки 100 мс после прогрева. «вовремя» — снимок записан и отправлен "
                 "приложением Ryu не позже %.0f мс после конца такта; «поздно» — позже; «потерян» — Ryu его отправил, "
                 "но в сырой записи его нет (пропуск номера снимка: переполнен приёмный буфер сокета, пока сборщик был "
                 "занят, или снимок не собрался из частей); «пропущен» — Ryu снимка за эту точку не отправлял (его цикл "
                 "был ещё занят)." % (", ".join(args.paths), len(res), args.deadline_ms))
    lines.append("")
    lines.append("| Класс | точек сетки | вовремя | поздно | потерян | пропущен Ryu |")
    lines.append("|---|---|---|---|---|---|")
    rows = [(SHORT.get(c, c), tot[i]) for i, c in enumerate(CLASSES)] + [("все атаки", tot[1:].sum(axis=0)),
                                                                          ("все такты", tot.sum(axis=0))]
    for name, c in rows:
        n = int(c.sum())
        lines.append("| %s | %d | %s |" % (name, n, " | ".join("%.1f %%" % (100.0 * x / n) if n else "—" for x in c)))
    lines.append("")
    lines.append("По прогонам (такты атак: поздно / потерян / пропущен Ryu, %; потерянных снимков всего):")
    lines.append("")
    lines.append("| Прогон | поздно | потерян | пропущен Ryu | потеряно снимков |")
    lines.append("|---|---|---|---|---|")
    for r in res:
        a = r["counts"][1:].sum(axis=0)
        n = int(a.sum())
        lines.append("| %s | %s | %d |" % (r["run"], " | ".join("%.1f" % (100.0 * a[j] / n) if n else "—" for j in (1, 2, 3)),
                                           r["seq_lost"]))
    text = "\n".join(lines) + "\n"
    print(text)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
