"""Scenario log of a testbed run and labels of telemetry ticks.

The scenario runner (stand/mininet/run_scenario.py) writes one JSON object per
line; times ``t`` are on the same (PTP) clock as telemetry timestamps::

    {"event": "run_start",    "t": 1728374600.0, "topology": "fig3_1", "seed": 3, ...}
    {"event": "warmup_end",   "t": 1728374630.0}
    {"event": "attack_start", "t": 1728374671.2, "class": "DDoS", "id": 1,
     "attacker": ["h1", "h2"], "victim": "h6", "params": {"kind": "syn", "rate_pps": 4000}}
    {"event": "attack_end",   "t": 1728374702.9, "class": "DDoS", "id": 1}
    {"event": "run_end",      "t": 1728375800.0}
    {"event": "discard",      "t": 1728374610.0, "reason": "switch s3 did not register"}

Labelling rule (section 2.6): a record gets the class of the attack whose
injection interval [attack_start, attack_end) contains it, otherwise Normal.
The same rule is used by ``dt_catgard.data.stand.labels_from_scenario``.
"""
from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..schema import CLASSES, NORMAL

EVENTS = ("run_start", "warmup_end", "attack_start", "attack_end", "run_end", "discard")


@dataclass
class Interval:
    start: float
    end: float
    cls: str
    id: Any = None


class ScenarioLog:
    """In-memory list of scenario events with JSON-lines persistence.

    ``ScenarioLog(path)`` appends every event to ``path`` as it is logged (flushed and
    fsync'ed, so the log survives a crash of the runner); ``ScenarioLog.load(path)``
    reads a finished log.
    """

    def __init__(self, path: Optional[str] = None, clock: Callable[[], float] = time.time):
        self.path = path
        self.clock = clock
        self.events: List[Dict[str, Any]] = []
        self._lock = threading.Lock()
        self._next_id = 1

    # ------------------------------------------------------------- writing
    def log(self, event: str, t: Optional[float] = None, **fields: Any) -> Dict[str, Any]:
        if event not in EVENTS:
            raise ValueError(f"unknown scenario event {event!r}")
        if event in ("attack_start", "attack_end"):
            cls = fields.get("class")
            if cls not in CLASSES or cls == CLASSES[NORMAL]:
                raise ValueError(f"attack events need an attack class, got {cls!r}")
        rec = {"event": event, "t": float(self.clock() if t is None else t)}
        rec.update(fields)
        with self._lock:
            self.events.append(rec)
            if self.path:
                with open(self.path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, sort_keys=True) + "\n")
                    fh.flush()
                    os.fsync(fh.fileno())
        return rec

    def attack_start(self, cls: str, attacker: Sequence[str], victim: Optional[str],
                     params: Optional[Dict[str, Any]] = None, t: Optional[float] = None) -> int:
        with self._lock:
            aid = self._next_id
            self._next_id += 1
        self.log("attack_start", t=t, **{"class": cls, "id": aid, "attacker": list(attacker),
                                         "victim": victim, "params": dict(params or {})})
        return aid

    def attack_end(self, cls: str, aid: int, t: Optional[float] = None, **fields: Any) -> None:
        """End of episode aid; extra fields (e.g. measured: what the generators report they sent) are
        logged as they are, None values left out."""
        rec = {"class": cls, "id": aid}
        rec.update({k: v for k, v in fields.items() if v is not None})
        self.log("attack_end", t=t, **rec)

    # ------------------------------------------------------------- reading
    @classmethod
    def load(cls, path: str) -> "ScenarioLog":
        log = cls(None)
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    log.events.append(json.loads(line))
        ids = [e.get("id") for e in log.events if isinstance(e.get("id"), int)]
        log._next_id = (max(ids) + 1) if ids else 1
        log.path = path
        return log

    @classmethod
    def from_events(cls, events: Sequence[Dict[str, Any]]) -> "ScenarioLog":
        log = cls(None)
        log.events = [dict(e) for e in events]
        return log

    def first(self, event: str) -> Optional[float]:
        ts = [e["t"] for e in self.events if e["event"] == event]
        return min(ts) if ts else None

    @property
    def run_start(self) -> Optional[float]:
        return self.first("run_start")

    @property
    def warmup_end(self) -> Optional[float]:
        return self.first("warmup_end")

    @property
    def run_end(self) -> Optional[float]:
        return self.first("run_end")

    @property
    def discarded(self) -> Optional[str]:
        for e in self.events:
            if e["event"] == "discard":
                return str(e.get("reason", "discarded"))
        return None

    def intervals(self) -> List[Interval]:
        """Attack injection intervals; an attack without attack_end lasts until run_end (or forever)."""
        opened: Dict[Any, Dict[str, Any]] = {}
        out: List[Interval] = []
        for ev in sorted(self.events, key=lambda e: e["t"]):
            if ev["event"] == "attack_start":
                opened[ev.get("id", ev["class"])] = ev
            elif ev["event"] == "attack_end":
                st = opened.pop(ev.get("id", ev["class"]), None)
                if st is not None:
                    out.append(Interval(st["t"], ev["t"], st["class"], st.get("id")))
        end = self.run_end if self.run_end is not None else float("inf")
        for st in opened.values():
            out.append(Interval(st["t"], end, st["class"], st.get("id")))
        return sorted(out, key=lambda iv: iv.start)


def labels_for_ticks(tick_times: Sequence[float], log: ScenarioLog) -> np.ndarray:
    """Class index (schema.CLASSES) per tick time: the attack whose [start, end) contains it.

    ``tick_times`` are the times the records refer to (tick end, as for the twin's
    TickRecord.time), on the same clock as the scenario log. Overlapping attacks:
    the one that started later wins.
    """
    tt = np.asarray(tick_times, dtype=float)
    labels = np.full(tt.shape, NORMAL, dtype=np.int64)
    for iv in log.intervals():
        labels[(tt >= iv.start) & (tt < iv.end)] = CLASSES.index(iv.cls)
    return labels


def warmup_mask(tick_times: Sequence[float], log: ScenarioLog) -> np.ndarray:
    """True for ticks before the end of the warm-up (to be dropped from data sets)."""
    tt = np.asarray(tick_times, dtype=float)
    w = log.warmup_end
    if w is None:
        return np.ones(tt.shape, dtype=bool)
    return tt < w


def run_window(log: ScenarioLog) -> Tuple[Optional[float], Optional[float]]:
    return log.run_start, log.run_end
