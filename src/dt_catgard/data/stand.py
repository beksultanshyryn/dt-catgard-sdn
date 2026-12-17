"""Data set from a testbed recording.

Input:
  * telemetry JSON lines recorded by the collector service (one TelemetryMessage
    per line: seq, tick, timestamp, received_at, node_values, edge_values with
    null for missing values, schema_version, topology_version);
  * the scenario log written by stand/mininet/run_scenario.py (JSON lines of
    run_start / warmup_end / attack_start / attack_end / run_end / discard events).
The messages go through the same digital twin as synthetic data (validation,
smoothing, fill and masks, freshness); ticks before warmup_end are dropped and
every tick gets the label of the attack whose injection interval contains it
(otherwise Normal). A discarded run (section 3.1 rejection criteria) raises.
"""
from __future__ import annotations

import json
from typing import Callable, List, Optional

import numpy as np

from ..config import Config
from ..schema import CLASSES, SCHEMA_VERSION, V1_DEFAULT_KIND, VARIANTS
from ..telemetry import TelemetryMessage
from ..twin import run_twin
from .build import make_topology
from .store import TickDataset


def read_messages(path: str) -> List[TelemetryMessage]:
    msgs = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            nv = np.array([[np.nan if v is None else v for v in row] for row in d["node_values"]], dtype=np.float32)
            ev = np.array([[np.nan if v is None else v for v in row] for row in d["edge_values"]], dtype=np.float32)
            msgs.append(TelemetryMessage(seq=int(d["seq"]), tick=int(d["tick"]), timestamp=float(d["timestamp"]),
                                         received_at=float(d["received_at"]), node_values=nv, edge_values=ev,
                                         schema_version=d.get("schema_version", SCHEMA_VERSION),
                                         topology_version=int(d.get("topology_version", 0))))
    return msgs


def read_scenario(path: str) -> List[dict]:
    with open(path, "r", encoding="utf-8") as fh:
        return [json.loads(l) for l in fh if l.strip()]


def labels_from_scenario(events: List[dict], tick_end_times: np.ndarray) -> np.ndarray:
    """Class index per tick: the attack whose [attack_start, attack_end) interval contains the tick end."""
    labels = np.zeros(len(tick_end_times), dtype=np.int64)
    open_: dict = {}
    intervals = []
    for ev in sorted(events, key=lambda e: e["t"]):
        if ev["event"] == "attack_start":
            open_[ev.get("id", ev["class"])] = ev
        elif ev["event"] == "attack_end":
            st = open_.pop(ev.get("id", ev["class"]), None)
            if st is not None:
                intervals.append((st["t"], ev["t"], st["class"]))
    for t0, t1, cls in intervals:
        labels[(tick_end_times >= t0) & (tick_end_times < t1)] = CLASSES.index(cls)
    return labels


def variants_from_scenario(events: List[dict], tick_end_times: np.ndarray) -> np.ndarray:
    """Attack kind per tick (index into schema.VARIANTS; 0 = no attack), same intervals as the labels.
    Episodes of attack set v1 without a logged kind get the one kind v1 had for their class (DDoS logged
    its kind)."""
    out = np.zeros(len(tick_end_times), dtype=np.int16)
    open_: dict = {}
    for ev in sorted(events, key=lambda e: e["t"]):
        if ev["event"] == "attack_start":
            open_[ev.get("id", ev["class"])] = ev
        elif ev["event"] == "attack_end":
            st = open_.pop(ev.get("id", ev["class"]), None)
            if st is None:
                continue
            p = st.get("params") or {}
            kind = p.get("kind") or p.get("subtype") or V1_DEFAULT_KIND.get(st["class"])
            name = "%s:%s" % (st["class"], kind)
            if name in VARIANTS:
                out[(tick_end_times >= st["t"]) & (tick_end_times < ev["t"])] = VARIANTS.index(name)
    return out


def build_from_recording(cfg: Config, telemetry: str, scenario: str, topology: str = "fig3_1",
                         out_dir: Optional[str] = None, log: Callable[[str], None] = print) -> TickDataset:
    if not telemetry or not scenario:
        raise SystemExit("build-dataset needs --telemetry and --scenario")
    events = read_scenario(scenario)
    discard = [e for e in events if e["event"] == "discard"]
    if discard:
        raise SystemExit(f"run was discarded by the scenario runner: {discard[0].get('reason')}")
    starts = [e["t"] for e in events if e["event"] == "run_start"]
    warm = [e["t"] for e in events if e["event"] == "warmup_end"]
    if not starts or not warm:
        raise SystemExit("scenario log has no run_start / warmup_end events")
    topo = make_topology(topology)
    msgs = read_messages(telemetry)
    if not msgs:
        raise SystemExit("no telemetry messages")
    tick_s = cfg.telemetry.tick_ms / 1000.0
    t0 = starts[0]
    n_ticks = max(m.tick for m in msgs) + 1
    # timestamps of the recording are absolute (PTP clock); the twin works relative to run start
    for m in msgs:
        m.timestamp -= t0
        m.received_at -= t0
    records = run_twin(topo, cfg.twin, msgs, n_ticks, tick_s=tick_s)
    tick_end = np.array([r.time for r in records]) + t0
    labels = labels_from_scenario(events, tick_end)
    variant = variants_from_scenario(events, tick_end)
    first = int(np.searchsorted(tick_end, warm[0]))
    ds = TickDataset.from_records(records, labels, run_id=0, edge_index=topo.edge_index(), start=first,
                                  meta=dict(source="stand", telemetry=str(telemetry), scenario=str(scenario)),
                                  variant=variant)
    ds.meta.update(topology=topology, node_names=topo.node_names, tick_ms=cfg.telemetry.tick_ms)
    if out_dir:
        ds.save(out_dir)
        log(f"saved {ds.n_ticks} ticks to {out_dir}: {ds.class_counts()}")
    return ds


def merge_runs(dirs: List[str], out_dir: str) -> TickDataset:
    """Concatenate several recorded runs (in time order) into one data set with run ids."""
    parts = []
    for i, d in enumerate(dirs):
        p = TickDataset.load(d)
        p.run_id[:] = i
        parts.append(p)
    ds = TickDataset.concat(parts)
    ds.save(out_dir)
    return ds


def build_from_runs(cfg: Config, runs_dir: str, topology: str = "fig3_1", out_dir: Optional[str] = None,
                    log: Callable[[str], None] = print, include_failed: bool = False,
                    telemetry_name: str = "run.jsonl", check_name: str = "check.json") -> TickDataset:
    """One data set from every finished run under runs_dir (sub-directories in name order,
    e.g. r01, r02, ...; each with run.jsonl and scenario.jsonl). Discarded or unfinished runs
    are skipped, and so are runs whose check.json (written by run_stand.sh with `dtcg
    check-run --out`) has the verdict FAIL, unless include_failed. Runs are concatenated in
    that order, so the time split puts the last runs into the test part, as with the
    synthetic data. telemetry_name / check_name: files of each run to use (e.g. run_replay.jsonl
    and check_replay.json written by stand/scripts/after_series.sh)."""
    from pathlib import Path
    parts = []
    for d in sorted(p for p in Path(runs_dir).iterdir() if p.is_dir()):
        tel, sc = d / telemetry_name, d / "scenario.jsonl"
        if not (tel.exists() and sc.exists()):
            continue
        events = read_scenario(str(sc))
        kinds = {e["event"] for e in events}
        if "discard" in kinds or "run_end" not in kinds:
            log(f"skip {d.name}: {'discarded' if 'discard' in kinds else 'no run_end'}")
            continue
        chk = d / check_name
        if chk.exists() and not include_failed:
            import json
            with open(chk, "r", encoding="utf-8") as fh:
                rep = json.load(fh)
            if rep.get("verdict") == "FAIL":
                log(f"skip {d.name}: check-run verdict FAIL ({'; '.join(rep.get('errors', []))})")
                continue
        ds = build_from_recording(cfg, str(tel), str(sc), topology, None, log=log)
        ds.run_id[:] = len(parts)
        ds.meta.update(run_dir=str(d))
        parts.append(ds)
        log(f"{d.name}: {ds.n_ticks} ticks {ds.class_counts()}")
    if not parts:
        raise SystemExit(f"no finished runs under {runs_dir}")
    ds = TickDataset.concat(parts)
    ds.meta.update(source="stand", topology=topology, tick_ms=cfg.telemetry.tick_ms,
                   run_dirs=[p.meta.get("run_dir") for p in parts])
    if out_dir:
        ds.save(out_dir)
        log(f"saved {ds.n_ticks} ticks from {len(parts)} runs to {out_dir}: {ds.class_counts()}")
    return ds
