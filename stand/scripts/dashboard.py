"""Live view of a testbed run in the browser: the topology of fig. 3.1 with its load, the attack
going on and the event log of the scenario, the state of the digital twin, the flow table of a
switch, the date and the identity of the run. It only reads what the stand already produces --
nothing is drawn by hand:

  * GET /dtcg/state of the Ryu app: switches, connection, number of rules, LLDP links;
  * the last message of the collector (run.jsonl): features of the tick (Packet-In, Flow-Mod,
    CPU of the controller, TCAM, entropy, packets per second on the links ...);
  * the digital twin (section 2.2) over the same messages: dt_catgard.twin.DigitalTwin with the
    settings of the config (the module and settings that build the data set), stepped tick by
    tick as the messages come: validation, smoothing (2.2), fill and masks, freshness (2.3) --
    the graph G_t of the tick that goes into the window of the detector;
  * the scenario log (scenario.jsonl): warm-up, attack episodes with their parameters;
  * ovs-ofctl dump-flows of the selected switch (needs root);
  * run_info.txt: date, commit, options.

Run from the repository root while a run is going on (or after it, to look at its last state):

    sudo .venv/bin/python stand/scripts/dashboard.py                      # newest run under runs/stand
    sudo .venv/bin/python stand/scripts/dashboard.py --run runs/stand/s2  # newest run of series s2
    sudo .venv/bin/python stand/scripts/dashboard.py --run runs/stand/s2/r07
    # then open http://localhost:8090 in a browser

With a directory of runs (or --run auto) the page follows the newest run, so it moves on with a
series. The twin uses configs/stand.yaml (deadline 50 ms); --config configs/stand_offline.yaml
shows the twin of the offline evaluation (2 s). The detector and the response do not run here
(the detector is evaluated offline on the recorded runs).
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
import urllib.request
from collections import Counter, deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
if os.path.join(REPO, "src") not in sys.path:
    sys.path.insert(0, os.path.join(REPO, "src"))

from dt_catgard.config import TwinCfg, load_config  # noqa: E402
from dt_catgard.data.build import make_topology  # noqa: E402
from dt_catgard.schema import EDGE_INDEX, NODE_INDEX, SCHEMA_VERSION  # noqa: E402
from dt_catgard.telemetry import TelemetryMessage  # noqa: E402
from dt_catgard.twin import DigitalTwin  # noqa: E402

NODE_FEATURES_SHOWN = ("packet_in_rate", "flow_mod_rate", "cpu_util", "tcam_util", "src_entropy",
                       "dst_entropy", "new_flow_share", "failed_handshake_share", "rule_age",
                       "priority_conflicts", "version_divergence")
TWIN_NODE_SHOWN = ("packet_in_rate", "flow_mod_rate", "cpu_util", "mem_util", "tcam_util", "queue_occupancy",
                   "buffer_overflows", "rule_age", "priority_conflicts", "version_divergence", "src_entropy",
                   "dst_entropy", "new_flow_share", "failed_handshake_share")
TWIN_EDGE_SHOWN = ("packet_rate", "delay_residual", "path_stretch")
STATUS_CHAR = {"ok": "o", "stale": "s", "missing": "m", "quarantine": "q"}


def tail_lines(path: str, n: int = 1, chunk: int = 1 << 20):
    """Last n complete lines of a (possibly growing, large) text file."""
    try:
        with open(path, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            fh.seek(max(0, size - chunk))
            data = fh.read()
    except OSError:
        return []
    lines = data.split(b"\n")
    if not data.endswith(b"\n"):
        lines = lines[:-1]                    # last line still being written
    lines = [l for l in lines if l.strip()]
    if size > chunk and lines:
        lines = lines[1:]                     # first line of the chunk may be cut
    return [l.decode("utf-8", "replace") for l in lines[-n:]]


def read_events(path: str):
    try:
        with open(path, encoding="utf-8") as fh:
            return [json.loads(l) for l in fh if l.strip()]
    except (OSError, ValueError):
        return []


def ryu_state(url: str):
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/dtcg/state", timeout=1.0) as r:
            return json.loads(r.read().decode())
    except Exception:  # noqa: BLE001 - Ryu not running (yet / any more)
        return None


_FIELD = {k: re.compile(r"\b%s=([^,\s]+)" % k) for k in ("cookie", "table", "n_packets", "idle_timeout")}
_PRIO = re.compile(r"\bpriority=(\d+)(?:,(\S+))?")


def parse_flow_line(line: str):
    """One line of `ovs-ofctl dump-flows` -> dict (None for header lines)."""
    head, sep, actions = line.strip().partition(" actions=")
    if not sep:
        return None
    m = _PRIO.search(head)
    if m is None:
        return None
    f = {k: (r.search(head).group(1) if r.search(head) else None) for k, r in _FIELD.items()}
    return dict(table=int(f["table"] or 0), priority=int(m.group(1)), match=m.group(2) or "*", actions=actions,
                packets=int(f["n_packets"] or 0), idle=int(f["idle_timeout"] or 0), cookie=f["cookie"])


def dump_flows(switch: str, limit: int = 14):
    """Rules of a switch from ovs-ofctl (root): count and the first `limit` by priority, packets."""
    try:
        out = subprocess.run(["ovs-ofctl", "-O", "OpenFlow13", "dump-flows", switch], capture_output=True,
                             text=True, timeout=2.0)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"error": str(exc), "count": None, "rules": []}
    if out.returncode != 0:
        return {"error": (out.stderr or "ovs-ofctl failed").strip()[:200], "count": None, "rules": []}
    rules = [r for r in (parse_flow_line(l) for l in out.stdout.splitlines()) if r is not None]
    rules.sort(key=lambda r: (-r["priority"], -r["packets"]))
    return {"error": None, "count": len(rules), "rules": rules[:limit]}


def run_info(path: str):
    info = {}
    try:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                k, _, v = line.partition(":")
                if v:
                    info[k.strip()] = v.strip()
    except OSError:
        pass
    return info


def _mtime(path: str) -> float:
    try:
        return os.path.getmtime(path)
    except OSError:
        return -1.0


def _size(path: str) -> int:
    try:
        return os.path.getsize(path)
    except OSError:
        return 0


def _fin(x, nd: int = 4):
    """A float for JSON (the page cannot parse NaN / Infinity)."""
    x = float(x)
    return round(x, nd) if math.isfinite(x) else None


def find_latest_run(root: str):
    """Newest run directory (one with scenario.jsonl) at most two levels under root, by the time
    its scenario log or telemetry was last written; None if there is none."""
    best, best_t = None, -1.0
    for sc in glob.glob(os.path.join(root, "*", "scenario.jsonl")) + \
            glob.glob(os.path.join(root, "*", "*", "scenario.jsonl")):
        d = os.path.dirname(sc)
        t = max(_mtime(sc), _mtime(os.path.join(d, "run.jsonl")))
        if t > best_t:
            best, best_t = d, t
    return best


def message_from_line(line) -> TelemetryMessage:
    """One line of run.jsonl -> TelemetryMessage, as dt_catgard.data.stand.read_messages reads it."""
    d = json.loads(line)
    nv = np.array([[np.nan if v is None else v for v in row] for row in d["node_values"]], dtype=np.float32)
    ev = np.array([[np.nan if v is None else v for v in row] for row in d["edge_values"]], dtype=np.float32)
    return TelemetryMessage(seq=int(d["seq"]), tick=int(d["tick"]), timestamp=float(d["timestamp"]),
                            received_at=float(d["received_at"]), node_values=nv, edge_values=ev,
                            schema_version=d.get("schema_version", SCHEMA_VERSION),
                            topology_version=int(d.get("topology_version", 0)))


def _category(app, mask, age) -> str:
    """Data of one element of G_t: every applicable feature measured in this tick / some carried
    over from an earlier message (at most max_fill_ticks) / some masked / none present."""
    n = int(app.sum())
    if n == 0:
        return "n/a"
    present = int((mask & app).sum())
    if present == 0:
        return "masked"
    if int(((age == 0) & app).sum()) == n:
        return "measured"
    return "filled" if present == n else "partial"


class TwinView:
    """The digital twin over the collector messages of a run (run.jsonl), as the data set builder
    runs it (dt_catgard.data.stand: timestamps relative to run_start, a message offered at the
    first tick whose decision deadline is not earlier than its arrival -- run_twin), but
    incrementally: every call reads the lines added since the last call. A tick is stepped once
    no later line can still belong to it (the collector writes messages in the order they are
    ready), so the state shown for a tick is the one the data set gets for that tick."""

    HISTORY = 600            # ticks on the freshness strip (60 s)
    MAX_READ = 4 << 20       # bytes of run.jsonl per call while catching up with a long run

    def __init__(self, topology, twin_cfg: TwinCfg, tick_s: float = 0.1, telemetry: str = "run.jsonl",
                 config_name: str = ""):
        self.topo, self.cfg, self.tick_s = topology, twin_cfg, tick_s
        self.telemetry, self.config_name = telemetry, config_name
        self.names = list(topology.node_names)
        self.roles = [r.value for r in topology.roles]
        self.edges = [(d[0], d[1], d[2].name.lower()) for d in topology.directed]
        self.lock = threading.Lock()
        self._reset(None)

    def _reset(self, run):
        self.run = run
        self.offset = 0
        self.t0 = None
        self.twin = None
        self.pending = {}            # tick -> messages offered at that tick
        self.next_tick = 0
        self.max_msg_tick = -1
        self.r_last = None
        self.rec = None
        self.hist = deque(maxlen=self.HISTORY)
        self.c_all, self.c_warm = Counter(), Counter()
        self.bad_lines = 0
        self.more = False
        self.frozen = False          # replay position reached (--at)

    def params(self):
        c = self.cfg
        return dict(alpha=c.alpha, kappa_s=c.kappa_s, deadline_ms=c.deadline_ms, max_fill_ticks=c.max_fill_ticks,
                    max_skew_ms=c.max_skew_ms, freshness_min=c.freshness_min, config=self.config_name,
                    telemetry=self.telemetry)

    def _read(self, path: str):
        try:
            size = os.path.getsize(path)
        except OSError:
            return [], False
        with open(path, "rb") as fh:
            fh.seek(self.offset)
            data = fh.read(self.MAX_READ)
            if data and b"\n" not in data and len(data) == self.MAX_READ:
                data += fh.readline()             # a line longer than the read size
        cut = data.rfind(b"\n")
        if cut < 0:
            return [], False                     # nothing complete yet (last line still being written)
        self.offset += cut + 1
        return [l for l in data[:cut + 1].split(b"\n") if l.strip()], self.offset < size

    def update(self, run, events, now=None, limit_s=None):
        """limit_s: replay -- messages received later than limit_s seconds after run_start are ignored and
        the state is frozen at that moment (--at)."""
        now = time.time() if now is None else now
        with self.lock:
            path = os.path.join(run, self.telemetry) if run else None
            if run != self.run or (path and _size(path) < self.offset):    # other run, or the file written anew
                self._reset(run)
            if not run:
                return self._error("нет прогона")
            starts = [e["t"] for e in events if e.get("event") == "run_start" and "t" in e]
            if not starts:
                return self._error("в журнале сценария нет run_start: прогон ещё не начался")
            if self.t0 is None:
                self.t0 = float(starts[0])
                self.twin = DigitalTwin(self.topo, self.cfg, tick_s=self.tick_s)
            ended = any(e.get("event") in ("run_end", "discard") for e in events)
            warm = next((e["t"] for e in events if e.get("event") == "warmup_end" and "t" in e), None)
            warm_tick = None if warm is None else int(math.ceil((warm - self.t0) / self.tick_s - 1.0 - 1e-9))
            if limit_s is not None and self.frozen:
                lines, self.more = [], False
            else:
                lines, self.more = self._read(path)
            dl, dt = self.cfg.deadline_ms / 1000.0, self.tick_s
            for line in lines:
                try:
                    m = message_from_line(line)
                except (ValueError, KeyError, TypeError, IndexError):
                    self.bad_lines += 1
                    continue
                m.timestamp -= self.t0
                m.received_at -= self.t0
                if m.tick < 0:
                    continue
                if limit_s is not None and m.received_at > limit_s:
                    self.frozen, self.more = True, False
                    break
                k = max(m.tick, int(math.ceil((m.received_at - dl) / dt - 1.0 - 1e-9)), self.next_tick)
                self.pending.setdefault(k, []).append(m)
                self.max_msg_tick = max(self.max_msg_tick, m.tick)
                self.r_last = m.received_at if self.r_last is None else max(self.r_last, m.received_at)
            if self.r_last is not None:
                if limit_s is not None and self.frozen:
                    safe = min(self.max_msg_tick + 1, max(self.next_tick, int(math.floor(limit_s / dt)) - 1))
                elif ended and not self.more:
                    safe = self.max_msg_tick + 1         # recording over: its ticks, as run_twin
                else:
                    safe = max(self.max_msg_tick + 1, int(math.ceil((self.r_last - dl) / dt - 1.0 - 1e-9)))
                for t in range(self.next_tick, safe):
                    rec = self.twin.step(t, self.pending.pop(t, ()))
                    st = rec.status or "missing"
                    fresh_ok = rec.freshness >= self.cfg.freshness_min
                    self.hist.append((t, STATUS_CHAR.get(st, "m"), _fin(rec.freshness, 3)))
                    for c in ((self.c_all, self.c_warm) if warm_tick is not None and t >= warm_tick
                              else (self.c_all,)):
                        c["ticks"] += 1
                        c[st] += 1
                        c["fresh_ok"] += int(fresh_ok)
                    self.rec = rec
                self.next_tick = max(self.next_tick, safe)
                if ended and not self.more:
                    self.pending.clear()
            return self._out(now, ended, warm_tick, events)

    def _error(self, text):
        return {"ok": False, "error": text, "params": self.params()}

    def _attacks(self, events):
        out, open_ = [], {}
        for e in events:
            if e.get("event") == "attack_start":
                open_[e.get("id", e.get("class"))] = e
            elif e.get("event") == "attack_end":
                s = open_.pop(e.get("id", e.get("class")), None)
                if s is not None:
                    out.append([self._tick_of(s["t"]), self._tick_of(e["t"]), s.get("class")])
        out += [[self._tick_of(s["t"]), None, s.get("class")] for s in open_.values()]
        return out

    def _tick_of(self, t):
        return round((float(t) - self.t0) / self.tick_s - 1.0, 1)

    def _out(self, now, ended, warm_tick, events):
        out = {"ok": self.rec is not None, "error": None, "params": self.params(), "live": not ended,
               "catching_up": self.more, "bad_lines": self.bad_lines}
        if self.rec is None:
            out["error"] = "ждёт первых сообщений сборщика"
            return out
        rec, tw = self.rec, self.twin
        big = np.iinfo(np.int32).max
        nodes = {}
        for i, name in enumerate(self.names):
            app, mask, age = tw.node_app[i], rec.node_mask[i], tw.node_age[i]
            vals = {}
            for f in TWIN_NODE_SHOWN:
                j = NODE_INDEX[f]
                if app[j]:
                    vals[f] = [_fin(rec.node_x[i, j]) if mask[j] else None,
                               int(age[j]) if age[j] < big else None]
            nodes[name] = {"role": self.roles[i], "status": _category(app, mask, age),
                           "present": int((mask & app).sum()), "applicable": int(app.sum()), "values": vals}
        edges = {}
        for j, (u, v, kind) in enumerate(self.edges):
            app, mask, age = tw.edge_app[j], rec.edge_mask[j], tw.edge_age[j]
            vals = {}
            for f in TWIN_EDGE_SHOWN:
                k = EDGE_INDEX[f]
                if app[k]:
                    vals[f] = [_fin(rec.edge_x[j, k]) if mask[k] else None,
                               int(age[k]) if age[k] < big else None]
            edges["%s>%s" % (u, v)] = {"kind": kind, "status": _category(app, mask, age),
                                       "present": int((mask & app).sum()), "applicable": int(app.sum()),
                                       "values": vals}
        n_app = int(tw.node_app.sum() + tw.edge_app.sum())
        n_have = int(tw.node_have[tw.node_app].sum() + tw.edge_have[tw.edge_app].sum())
        never = ([f"{self.names[i]}.{f}" for i in range(len(self.names)) for f, j in NODE_INDEX.items()
                  if tw.node_app[i, j] and not tw.node_have[i, j]] +
                 [f"{u}>{v}.{f}" for e, (u, v, _) in enumerate(self.edges) for f, k in EDGE_INDEX.items()
                  if tw.edge_app[e, k] and not tw.edge_have[e, k]])[:6]
        h = list(self.hist)
        counts = self.c_warm if warm_tick is not None and self.c_warm["ticks"] else self.c_all
        t_end = self.t0 + rec.time
        out.update({
            "tick": rec.tick, "t": t_end, "lag_s": round(now - t_end, 1), "status": rec.status or "missing",
            "freshness": _fin(rec.freshness, 3),
            "automation_allowed": bool(rec.freshness >= self.cfg.freshness_min),
            "initialised": tw.initialised, "measured_once": [n_have, n_app], "never_measured": never,
            "present": [int(rec.node_mask.sum() + rec.edge_mask.sum()), n_app],
            "counts": dict(counts), "counts_after_warmup": counts is self.c_warm,
            "messages": {"accepted": tw.stats.accepted, "late": tw.stats.late,
                         "quarantined": tw.stats.quarantined, "rejected_schema": tw.stats.rejected_schema,
                         "rejected_sequence": tw.stats.rejected_sequence},
            "history": {"first_tick": h[0][0] if h else None, "status": "".join(x[1] for x in h),
                        "freshness": [x[2] for x in h]},
            "warmup_tick": warm_tick, "attacks": self._attacks(events),
            "nodes": nodes, "edges": edges,
        })
        return out


class State:
    def __init__(self, run: str, ryu: str, topology: str, twin_cfg: TwinCfg = None, tick_s: float = 0.1,
                 config_name: str = "", telemetry: str = "run.jsonl", runs_root: str = "runs/stand",
                 at: float = None):
        self.at = at                      # replay: seconds after run_start at which the page is frozen
        self._recent_cache = {}
        self.target = (run or "auto").rstrip("/")
        self.runs_root = runs_root
        self.run = self.target
        self.ryu = ryu
        self.topo = make_topology(topology)
        self.nodes = [n.name for n in self.topo.nodes]
        self.edges = [(d[0], d[1], d[2].name) for d in self.topo.directed]
        self.twin = TwinView(self.topo, twin_cfg or TwinCfg(), tick_s, telemetry, config_name)
        self._resolved = (-1e9, None)

    def resolve_run(self, now: float):
        if self.target != "auto" and (os.path.exists(os.path.join(self.target, "scenario.jsonl"))
                                      or not os.path.isdir(self.target)):
            return self.target
        t, run = self._resolved
        if now - t > 2.0:
            run = find_latest_run(self.runs_root if self.target == "auto" else self.target)
            self._resolved = (now, run)
        return run

    def _recent_until(self, path: str, limit: float, n: int = 8):
        """The last n lines of the telemetry file with a timestamp not later than limit (replay)."""
        key = (path, limit)
        if key in self._recent_cache:
            return self._recent_cache[key]
        keep = deque(maxlen=n)
        pat = re.compile(rb'"timestamp":\s*([0-9.]+)')
        try:
            with open(path, "rb") as fh:
                for line in fh:
                    m = pat.search(line)
                    if not m:
                        continue
                    t = float(m.group(1))
                    if t > limit + 2.0:
                        break
                    if t <= limit:
                        keep.append(line)
        except OSError:
            return []
        self._recent_cache[key] = list(keep)
        return self._recent_cache[key]

    def snapshot(self, switch: str):
        now = time.time()
        run = self.resolve_run(now)
        self.run = run or self.target
        events = read_events(os.path.join(run, "scenario.jsonl")) if run else []
        limit = None
        if self.at is not None:
            ts0 = next((e["t"] for e in events if e.get("event") == "run_start" and "t" in e), None)
            if ts0 is not None:
                limit = ts0 + self.at
                events = [e for e in events if not isinstance(e.get("t"), (int, float)) or e["t"] <= limit]
                now = limit
        phase, attack = "нет прогона", None
        t_start = next((e["t"] for e in events if e.get("event") == "run_start"), None)
        if t_start is not None:
            phase = "разогрев"
        if any(e.get("event") == "warmup_end" for e in events):
            phase = "нормальный трафик"
        open_attack = None
        for e in events:
            if e.get("event") == "attack_start":
                open_attack = e
            elif e.get("event") == "attack_end":
                open_attack = None
        if open_attack is not None:
            phase = "атака"
            attack = {"class": open_attack.get("class"), "attackers": open_attack.get("attacker") or [],
                      "victim": open_attack.get("victim"), "params": open_attack.get("params"),
                      "t": open_attack.get("t")}
        if any(e.get("event") in ("run_end", "discard") for e in events):
            phase = "прогон завершён" if any(e.get("event") == "run_end" for e in events) else "прогон отбракован"
        log = []
        for e in events[-14:]:
            ev = e.get("event")
            text = ev
            if ev in ("attack_start", "attack_end"):
                p = e.get("params") or {}
                who = ",".join(e.get("attacker") or [])
                vic = e.get("victim") or ""
                extra = ", ".join("%s=%s" % (k, p[k]) for k in ("kind", "rate_pps", "new_flows_per_s", "exfil_mbps")
                                  if k in p)
                text = "%s %s %s%s%s" % (ev, e.get("class", ""), who, (" → " + vic) if vic else "",
                                         (" (" + extra + ")") if extra else "")
            log.append({"t": e.get("t"), "text": text})

        tel = None
        if run and limit is not None:
            recent = self._recent_until(os.path.join(run, self.twin.telemetry), limit)
        else:
            recent = tail_lines(os.path.join(run, self.twin.telemetry), 8) if run else []
        if recent:
            try:
                msgs = [json.loads(l) for l in recent]
                m = msgs[-1]
                # each value from the newest of the last 8 messages (1 s) that carries it: flow
                # features arrive every few ticks, the twin likewise keeps the last value
                nodes = {}
                for i, name in enumerate(self.nodes):
                    nodes[name] = {f: _latest(msgs, "node_values", i, NODE_INDEX[f]) for f in NODE_FEATURES_SHOWN}
                edges = {}
                for j, (u, v, kind) in enumerate(self.edges):
                    edges["%s>%s" % (u, v)] = {"kind": kind,
                                              "packet_rate": _latest(msgs, "edge_values", j, EDGE_INDEX["packet_rate"]),
                                              "byte_rate": _latest(msgs, "edge_values", j, EDGE_INDEX["byte_rate"])}
                tel = {"tick": m.get("tick"), "timestamp": m.get("timestamp"),
                       "delay_ms": round(1000.0 * (m["received_at"] - m["timestamp"]), 1)
                       if m.get("received_at") and m.get("timestamp") else None,
                       "age_s": round(now - m["timestamp"], 1) if m.get("timestamp") else None,
                       "nodes": nodes, "edges": edges}
            except (ValueError, KeyError, TypeError):
                tel = None
        st = ryu_state(self.ryu) if self.at is None else None
        return {
            "now": now, "run": self.run, "found": bool(run) and os.path.isdir(run),
            "follows": self.target == "auto" or run != self.target,
            "info": run_info(os.path.join(run, "run_info.txt")) if run else {},
            "phase": phase, "attack": attack, "log": log, "telemetry": tel,
            "twin": self.twin.update(run, events, now, limit_s=self.at),
            "ryu": None if st is None else {"switches": st.get("switches", {}), "links": st.get("links", []),
                                            "snapshots_sent": st.get("snapshots_sent"),
                                            "reactive_installs": st.get("reactive_installs")},
            "switch": switch, "flows": dump_flows(switch),
        }


def _latest(msgs, key, row_i, col_i):
    for m in reversed(msgs):
        rows = m.get(key) or []
        if row_i < len(rows):
            v = _num(rows[row_i], col_i)
            if v is not None:
                return v
    return None


def _num(row, i):
    try:
        v = row[i]
    except (IndexError, TypeError):
        return None
    return None if v is None else round(float(v), 3)


PAGE = r"""<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Стенд DT-CATGARD</title>
<style>
:root { --bg:#f6f7f9; --panel:#fff; --ink:#1d2330; --muted:#667085; --line:#d0d5dd; --ok:#12805c; --bad:#c4320a;
        --warn:#b54708; --accent:#2e5aac; --ctl:#7a5af8; }
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--ink); font:14px/1.4 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }
header { display:flex; flex-wrap:wrap; gap:8px 24px; align-items:baseline; padding:12px 20px; background:var(--panel);
         border-bottom:1px solid var(--line); }
header h1 { font-size:18px; margin:0; }
header .clock { font-variant-numeric:tabular-nums; font-weight:600; }
header .muted { color:var(--muted); }
main { display:grid; grid-template-columns: minmax(0, 1.35fr) minmax(0, 1fr); gap:16px; padding:16px 20px; }
section { background:var(--panel); border:1px solid var(--line); border-radius:8px; padding:12px 14px; min-width:0; }
section h2 { font-size:14px; margin:0 0 8px; color:var(--muted); font-weight:600; text-transform:uppercase; letter-spacing:.03em; }
.muted { color:var(--muted); }
.phase { display:inline-block; padding:2px 10px; border-radius:12px; font-weight:600; background:#ecfdf3; color:var(--ok); }
.phase.attack { background:#fef3f2; color:var(--bad); }
svg text { font-family:inherit; }
table { border-collapse:collapse; width:100%; font-size:12.5px; }
th, td { text-align:left; padding:3px 6px; border-bottom:1px solid #eef0f3; vertical-align:top; }
th { color:var(--muted); font-weight:600; }
td.num { text-align:right; font-variant-numeric:tabular-nums; }
td.mono, .mono { font-family:ui-monospace, SFMono-Regular, Menlo, monospace; font-size:12px; word-break:break-all; }
.tabs button { border:1px solid var(--line); background:#fff; padding:3px 10px; border-radius:6px; margin-right:4px; cursor:pointer; }
.tabs button.on { background:var(--accent); color:#fff; border-color:var(--accent); }
.kv { display:grid; grid-template-columns:auto 1fr; gap:2px 12px; font-size:13px; }
.kv div:nth-child(odd) { color:var(--muted); }
.log div { font-size:12.5px; padding:2px 0; border-bottom:1px solid #f2f4f7; }
.log .t { color:var(--muted); font-variant-numeric:tabular-nums; margin-right:8px; }
.log .attack_start { color:var(--bad); font-weight:600; }
.twin { display:grid; grid-template-columns: minmax(0, 1.35fr) minmax(0, 1fr); gap:16px; }
.lead { font-size:13px; margin:0 0 10px; }
.legend { display:flex; flex-wrap:wrap; gap:4px 14px; font-size:12px; color:var(--muted); margin:2px 0 8px; }
.legend i { display:inline-block; width:12px; height:12px; border-radius:6px; border:2px solid; vertical-align:-2px; margin-right:5px; }
.badge { display:inline-block; padding:1px 8px; border-radius:10px; font-weight:600; font-size:12.5px; }
.badge.ok { background:#ecfdf3; color:var(--ok); } .badge.bad { background:#fef3f2; color:var(--bad); }
.badge.warn { background:#fffaeb; color:var(--warn); }
.note { font-size:12px; color:var(--muted); margin-top:8px; }
#twinnodes td:first-child { font-weight:600; white-space:nowrap; }
@media (max-width: 900px) { main, .twin { grid-template-columns:1fr; } }
</style></head><body>
<header>
  <h1>DT-CATGARD — испытательный стенд</h1>
  <span class="clock" id="clock"></span>
  <span class="muted" id="ident"></span>
  <span id="phase" class="phase"></span>
</header>
<main>
  <section>
    <h2>Топология рис. 3.1 и нагрузка такта</h2>
    <svg id="topo" viewBox="0 0 1000 470" width="100%"></svg>
    <div class="muted" style="font-size:12px">Цвет коммутатора — заполнение таблицы потоков (TCAM); толщина канала — пакеты в секунду
    (признак packet_rate последнего сообщения сборщика); красная рамка — коммутатор не подключён к контроллеру;
    атакующие хосты — красным, жертва — оранжевым.</div>
  </section>
  <section>
    <h2>Телеметрия</h2>
    <div class="kv" id="tel"></div>
    <h2 style="margin-top:14px">Журнал сценария</h2>
    <div class="log" id="log"></div>
  </section>
  <section style="grid-column:1 / -1">
    <h2>Цифровой двойник — граф G<sub style="text-transform:none">t</sub> такта <span class="muted" id="twinhead" style="text-transform:none"></span></h2>
    <p class="lead">Двойник хранит не пакеты, а упорядоченный вектор состояния сети и граф топологии. Каждые 100 мс он проверяет
    сообщение сборщика (схема, порядок, метка времени PTP), обновляет состояние (признаки трафика X — как измерены, признаки
    состояния Z — сглаживанием (2.2)), заполняет пропуск последним значением не дольше двух тактов, потом маскирует, и считает
    свежесть (2.3). Граф G<sub>t</sub> — один кадр окна W<sub>t</sub> из 20 тактов, которое получает детектор.</p>
    <div class="twin">
      <div>
        <svg id="twinsvg" viewBox="0 0 1000 470" width="100%"></svg>
        <div class="legend">
          <span><i style="background:#d1fadf;border-color:#12805c"></i>все признаки измерены в этом такте</span>
          <span><i style="background:#fef0c7;border-color:#b54708"></i>часть — последнее значение (≤ 2 такта)</span>
          <span><i style="background:#fee4e2;border-color:#c4320a"></i>часть замаскирована (нет данных &gt; 2 тактов)</span>
          <span><i style="background:#f2f4f7;border-color:#98a2b3"></i>нет данных</span>
        </div>
        <svg id="strip" viewBox="0 0 1000 150" width="100%"></svg>
        <div class="muted" style="font-size:12px">Свежесть (2.3) по тактам за последние 60 с; пунктир — порог; полоса снизу — судьба
        сообщения такта: зелёный — принято вовремя, жёлтый — принято с опозданием (устаревшее), серый — сообщения нет, фиолетовый —
        карантин (PTP); розовым — интервалы атак по журналу сценария.</div>
      </div>
      <div>
        <div class="kv" id="twinkv"></div>
        <table id="twinnodes" style="margin-top:10px"><thead><tr><th>узел</th><th>данные</th><th>состояние в двойнике (значения G<sub>t</sub>)</th></tr></thead><tbody></tbody></table>
      </div>
    </div>
    <div class="note" id="twinnote"></div>
  </section>
  <section style="grid-column:1 / -1">
    <h2>Таблица потоков <span class="tabs" id="tabs"></span> <span class="muted" id="fcount" style="text-transform:none"></span></h2>
    <table><thead><tr><th>prio</th><th>табл.</th><th>совпадение</th><th>действия</th><th class="num">пакетов</th><th class="num">idle, с</th></tr></thead>
    <tbody id="flows"></tbody></table>
  </section>
</main>
<script>
const POS = {c0:[500,55], s1:[165,215], s2:[500,215], s3:[835,215],
             h1:[85,395], h2:[247,395], h3:[419,395], h4:[581,395], h5:[753,395], h6:[915,395]};
const LINKS = [["s1","s2"],["s2","s3"],["h1","s1"],["h2","s1"],["h3","s2"],["h4","s2"],["h5","s3"],["h6","s3"]];
const TWC = {measured:["#d1fadf","#12805c"], filled:["#fef0c7","#b54708"], partial:["#fee4e2","#c4320a"],
             masked:["#f2f4f7","#98a2b3"], "n/a":["#f2f4f7","#98a2b3"]};
const STC = {o:"#32d583", s:"#fdb022", m:"#98a2b3", q:"#9e77ed"};
let SW = "s1", last = null;
const fmt = (v, d=0) => (v === null || v === undefined || Number.isNaN(v)) ? "—" : Number(v).toFixed(d);
const comma = s => String(s).replace(".", ",");
const hhmmss = t => new Date(t*1000).toLocaleTimeString("ru-RU", {hour12:false});
function el(tag, attrs, text) { const e = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]); if (text !== undefined) e.textContent = text; return e; }
function heat(u) { // 0..1 -> light green .. red
  const x = Math.max(0, Math.min(1, u || 0)); const r = Math.round(220 + 35*x), g = Math.round(245 - 170*x), b = Math.round(225 - 170*x);
  return `rgb(${r},${g},${b})`; }
function draw(s) {
  const svg = document.getElementById("topo"); svg.innerHTML = "";
  const tel = s.telemetry || {nodes:{}, edges:{}}; const ryu = s.ryu || {switches:{}};
  const att = s.attack || {}; const attackers = new Set(att.attackers || []); const victim = att.victim;
  const pr = (a,b) => { const e1 = (tel.edges||{})[a+">"+b], e2 = (tel.edges||{})[b+">"+a];
    const v = [e1&&e1.packet_rate, e2&&e2.packet_rate].filter(x => x !== null && x !== undefined);
    return v.length ? Math.max(...v) : null; };
  for (const [a,b] of LINKS) { const p = pr(a,b); const w = 1.5 + Math.min(10, Math.log10(1+p)*2.2);
    const [x1,y1] = POS[a], [x2,y2] = POS[b];
    svg.appendChild(el("line", {x1,y1,x2,y2, stroke:"#98a2b3", "stroke-width":w}));
    svg.appendChild(el("text", {x:(x1+x2)/2+6, y:(y1+y2)/2-4, "font-size":12, fill:"#475467"}, fmt(p)+" пак/с")); }
  for (const s_ of ["s1","s2","s3"]) { const [x1,y1] = POS.c0, [x2,y2] = POS[s_]; const p = pr(s_,"c0");
    svg.appendChild(el("line", {x1,y1:y1+28,x2,y2:y2-30, stroke:"#7a5af8", "stroke-width":1.5+Math.min(8, Math.log10(1+p)*2), "stroke-dasharray":"6 5"}));
    svg.appendChild(el("text", {x:(x1+x2)/2+8, y:(y1+y2)/2+10, "font-size":11.5, fill:"#6941c6"}, "Packet-In "+fmt(p)+"/с")); }
  const c = tel.nodes.c0 || {}; const [cx,cy] = POS.c0;
  svg.appendChild(el("rect", {x:cx-120,y:cy-28,width:240,height:56,rx:8, fill:"#f4f3ff", stroke:"#7a5af8", "stroke-width":2}));
  svg.appendChild(el("text", {x:cx,y:cy-8,"text-anchor":"middle","font-weight":700}, "c0 — Ryu 4.34"));
  svg.appendChild(el("text", {x:cx,y:cy+12,"text-anchor":"middle","font-size":12}, `Packet-In ${fmt(c.packet_in_rate)}/с · Flow-Mod ${fmt(c.flow_mod_rate)}/с · CPU ${fmt(c.cpu_util)} %`));
  for (const s_ of ["s1","s2","s3"]) { const [x,y] = POS[s_]; const n = tel.nodes[s_] || {}; const r = (ryu.switches||{})[s_] || {};
    const ok = r.connected; svg.appendChild(el("rect", {x:x-85,y:y-30,width:170,height:60,rx:8, fill:heat((n.tcam_util||0)*2.5),
      stroke: ok ? "#12805c" : "#c4320a", "stroke-width": ok ? 2 : 4}));
    svg.appendChild(el("text", {x,y:y-10,"text-anchor":"middle","font-weight":700}, s_ + " (OVS)"));
    svg.appendChild(el("text", {x,y:y+8,"text-anchor":"middle","font-size":12}, `правил ${fmt(r.rules)} · TCAM ${n.tcam_util == null ? "—" : fmt(n.tcam_util*100,1)} %`));
    svg.appendChild(el("text", {x,y:y+23,"text-anchor":"middle","font-size":11.5,fill:"#475467"}, `возраст правил ${fmt(n.rule_age,1)} с`)); }
  for (const h of ["h1","h2","h3","h4","h5","h6"]) { const [x,y] = POS[h]; const n = tel.nodes[h] || {};
    const col = attackers.has(h) ? "#fee4e2" : (h === victim ? "#fef0c7" : "#f2f4f7");
    const st = attackers.has(h) ? "#c4320a" : (h === victim ? "#b54708" : "#98a2b3");
    svg.appendChild(el("rect", {x:x-75,y:y-28,width:150,height:56,rx:8, fill:col, stroke:st, "stroke-width":2}));
    svg.appendChild(el("text", {x,y:y-10,"text-anchor":"middle","font-weight":700}, `${h} 10.0.0.${h.slice(1)}`));
    svg.appendChild(el("text", {x,y:y+7,"text-anchor":"middle","font-size":11}, `H(src) ${fmt(n.src_entropy,2)} бит`));
    svg.appendChild(el("text", {x,y:y+21,"text-anchor":"middle","font-size":11,fill:"#475467"}, `SYN без ответа ${n.failed_handshake_share == null ? "—" : fmt(n.failed_handshake_share*100)} %`)); }
}
// value of a feature in the twin's G_t: [value or null (masked), ticks since measured]
function tv(n, f, scale=1, d=0) { const v = n && n.values ? n.values[f] : null; return (!v || v[0] === null) ? "—" : fmt(v[0]*scale, d); }
function worst(es) { const order = ["masked","partial","filled","measured"]; if (!es.length) return "masked";
  let w = "measured"; for (const e of es) if (order.indexOf(e.status) < order.indexOf(w)) w = e.status; return w; }
function emax(es, f) { const v = es.map(e => e.values && e.values[f] ? e.values[f][0] : null).filter(x => x !== null && x !== undefined);
  return v.length ? Math.max(...v) : null; }
function drawTwin(tw) {
  const svg = document.getElementById("twinsvg"); svg.innerHTML = "";
  if (!tw || !tw.ok) { svg.appendChild(el("text", {x:500, y:230, "text-anchor":"middle", fill:"#667085", "font-size":18},
    tw && tw.error ? tw.error : "нет данных двойника")); return; }
  const E = tw.edges || {}, N = tw.nodes || {};
  const pair = (a,b) => [E[a+">"+b], E[b+">"+a]].filter(Boolean);
  for (const [a,b] of LINKS) { const es = pair(a,b); const st = worst(es); const [x1,y1] = POS[a], [x2,y2] = POS[b];
    svg.appendChild(el("line", {x1,y1,x2,y2, stroke:TWC[st][1], "stroke-width":3, "stroke-dasharray": st === "masked" ? "5 5" : "none"}));
    svg.appendChild(el("text", {x:(x1+x2)/2+6, y:(y1+y2)/2-4, "font-size":12, fill:"#475467"}, fmt(emax(es,"packet_rate"))+" пак/с")); }
  for (const s_ of ["s1","s2","s3"]) { const es = pair("c0", s_); const st = worst(es); const [x1,y1] = POS.c0, [x2,y2] = POS[s_];
    svg.appendChild(el("line", {x1,y1:y1+30,x2,y2:y2-42, stroke:TWC[st][1], "stroke-width":2.5, "stroke-dasharray":"7 5"}));
    const dr = emax(es, "delay_residual"); const side = s_ === "s1" ? "end" : "start";
    const lx = s_ === "s2" ? x2 + 10 : (x1 + x2) / 2 + (s_ === "s1" ? -30 : 30), ly = (y1 + y2) / 2 + (s_ === "s2" ? 2 : -18);
    svg.appendChild(el("text", {x:lx, y:ly, "text-anchor":side, "font-size":11.5, fill:"#6941c6"}, `OpenFlow ${fmt(emax(es,"packet_rate"))} сообщ./с`));
    svg.appendChild(el("text", {x:lx, y:ly + 14, "text-anchor":side, "font-size":11.5, fill:"#6941c6"},
      `ΔRTT ${dr === null ? "—" : (dr >= 0 ? "+" : "") + comma(fmt(dr, Math.abs(dr) < 10 ? 1 : 0))} мс`)); }
  const node = (name, x, y, rx, ry, l1, l2) => { const n = N[name] || {}; const c = TWC[n.status] || TWC.masked;
    svg.appendChild(el("ellipse", {cx:x, cy:y, rx, ry, fill:c[0], stroke:c[1], "stroke-width":2.5}));
    svg.appendChild(el("text", {x, y:y-6, "text-anchor":"middle", "font-weight":700}, l1));
    svg.appendChild(el("text", {x, y:y+12, "text-anchor":"middle", "font-size":11.5}, l2)); };
  const c0 = N.c0 || {};
  node("c0", ...POS.c0, 130, 30, "c0 — контроллер", `Packet-In ${tv(c0,"packet_in_rate")}/с · CPU ${tv(c0,"cpu_util")} %`);
  for (const s_ of ["s1","s2","s3"]) { const n = N[s_] || {};
    node(s_, ...POS[s_], 92, 40, s_, `TCAM ${comma(tv(n,"tcam_util",100,1))} % · вне политики ${tv(n,"version_divergence",100)} %`); }
  for (const h of ["h1","h2","h3","h4","h5","h6"]) { const n = N[h] || {};
    node(h, ...POS[h], 72, 34, h, `H(src) ${comma(tv(n,"src_entropy",1,2))} · SYN ${tv(n,"failed_handshake_share",100)} %`); }
}
function drawStrip(tw) {
  const svg = document.getElementById("strip"); svg.innerHTML = "";
  const H = tw && tw.ok ? tw.history : null; if (!H || !H.freshness.length) return;
  const n = 600, x0 = 84, x1 = 990, y0 = 22, y1 = 104, sb = 110, sh = 12;
  const off = n - H.freshness.length, step = (x1 - x0) / n;
  const X = i => x0 + (i + off) * step; const Y = f => y1 - (y1 - y0) * f;
  const first = H.first_tick, lastTick = first + H.freshness.length - 1;
  for (const [a, b, cls] of (tw.attacks || [])) { const lo = Math.max(a, first), hi = Math.min(b === null ? lastTick + 1 : b, lastTick + 1);
    if (hi <= lo) continue;
    svg.appendChild(el("rect", {x:X(lo - first), y:y0 - 18, width:(hi - lo) * step, height:sb + sh - y0 + 18, fill:"#fee4e2", opacity:0.7}));
    svg.appendChild(el("text", {x:X(lo - first) + 4, y:y0 - 6, "font-size":11, fill:"#c4320a"}, "атака " + cls)); }
  if (tw.warmup_tick !== null && tw.warmup_tick >= first && tw.warmup_tick <= lastTick) {
    const x = X(tw.warmup_tick - first); svg.appendChild(el("line", {x1:x, y1:y0, x2:x, y2:sb + sh, stroke:"#667085", "stroke-dasharray":"2 3"}));
    svg.appendChild(el("text", {x:x + 4, y:y1 - 4, "font-size":11, fill:"#667085"}, "конец разогрева")); }
  for (const f of [0, 1]) { svg.appendChild(el("line", {x1:x0, y1:Y(f), x2:x1, y2:Y(f), stroke:"#eef0f3"}));
    svg.appendChild(el("text", {x:x0 - 8, y:Y(f) + 4, "text-anchor":"end", "font-size":11, fill:"#667085"}, f ? "1" : "0")); }
  const fm = tw.params.freshness_min;
  svg.appendChild(el("line", {x1:x0, y1:Y(fm), x2:x1, y2:Y(fm), stroke:"#c4320a", "stroke-dasharray":"6 4"}));
  svg.appendChild(el("text", {x:x0 - 8, y:Y(fm) + 4, "text-anchor":"end", "font-size":11, fill:"#c4320a"}, "порог " + comma(String(fm))));
  svg.appendChild(el("text", {x:x0 - 8, y:y0 - 6, "text-anchor":"end", "font-size":11, fill:"#667085"}, "свежесть"));
  svg.appendChild(el("polyline", {points:H.freshness.map((f, i) => `${X(i).toFixed(1)},${Y(f).toFixed(1)}`).join(" "),
    fill:"none", stroke:"#2e5aac", "stroke-width":1.6}));
  for (let i = 0; i < H.status.length; i++) svg.appendChild(el("rect", {x:X(i), y:sb, width:step + 0.4, height:sh, fill:STC[H.status[i]] || "#98a2b3"}));
  svg.appendChild(el("text", {x:x0 - 8, y:sb + 10, "text-anchor":"end", "font-size":11, fill:"#667085"}, "такт"));
  svg.appendChild(el("text", {x:x0, y:sb + sh + 14, "font-size":11, fill:"#667085"}, "−60 с"));
  svg.appendChild(el("text", {x:x1, y:sb + sh + 14, "text-anchor":"end", "font-size":11, fill:"#667085"}, "такт " + lastTick));
}
const STATUS_TEXT = {ok:["принято вовремя","ok"], stale:["вовремя не пришло; принято более раннее (устаревшее)","warn"],
  missing:["сообщения нет: значения — последние (≤ 2 такта), затем маска","bad"], quarantine:["карантин: метка времени PTP отклонилась > 1 мс","bad"]};
function renderTwin(s) {
  const tw = s.twin || {}; const p = tw.params || {};
  drawTwin(tw); drawStrip(tw);
  const head = document.getElementById("twinhead");
  head.textContent = tw.ok ? `· такт ${tw.tick} · срок ${comma(p.deadline_ms)} мс (${p.config || "настройки по умолчанию"})` : "";
  const kv = document.getElementById("twinkv"); kv.innerHTML = "";
  const add = (k, v, cls) => { const a = document.createElement("div"); a.textContent = k; const b = document.createElement("div");
    if (cls) { const sp = document.createElement("span"); sp.className = "badge " + cls; sp.textContent = v; b.append(sp); } else b.textContent = v; kv.append(a, b); };
  if (!tw.ok) { add("двойник", tw.error || "нет данных"); }
  else {
    const pct = x => tw.counts.ticks ? comma((100 * (x || 0) / tw.counts.ticks).toFixed(1)) + " %" : "—";
    add("такт двойника", `${tw.tick} · конец такта ${hhmmss(tw.t)}` + (tw.live ? ` · на ${comma(fmt(tw.lag_s,1))} с позади реального времени` : " · прогон завершён"));
    if (tw.catching_up) add("чтение записи", "догоняет запись сборщика…", "warn");
    const st = STATUS_TEXT[tw.status] || [tw.status, "warn"]; add("сообщение такта", st[0], st[1]);
    add("свежесть (2.3)", `${comma(fmt(tw.freshness,2))} ${tw.automation_allowed ? "≥" : "<"} ${comma(fmt(p.freshness_min,2))}: ` +
      (tw.automation_allowed ? "автоматическое реагирование допустимо" : "автоматика блокируется, только оповещение"), tw.automation_allowed ? "ok" : "bad");
    add("начальное состояние", tw.initialised ? "сформировано: каждый применимый признак измерен хотя бы раз"
      : `не сформировано: измерено ${tw.measured_once[0]} из ${tw.measured_once[1]}` + (tw.never_measured.length ? ` (нет: ${tw.never_measured.join(", ")}…)` : ""));
    add("признаки в Gₜ", `${tw.present[0]} из ${tw.present[1]} применимых с маской 1 (${comma((100*tw.present[0]/tw.present[1]).toFixed(0))} %); остальные — 0 с маской 0`);
    add(tw.counts_after_warmup ? "такты после разогрева" : "такты с начала прогона",
      `${tw.counts.ticks}: вовремя ${pct(tw.counts.ok)} · с опозданием ${pct(tw.counts.stale)} · без сообщения ${pct(tw.counts.missing)} · карантин ${pct(tw.counts.quarantine)}`);
    add("свежесть ≥ порога", `${pct(tw.counts.fresh_ok)} тактов`);
    const m = tw.messages; add("сообщения", `принято ${m.accepted} · позже срока ${m.late} · карантин ${m.quarantined} · отклонено: схема ${m.rejected_schema}, порядок ${m.rejected_sequence}`);
    add("параметры", `α ${comma(p.alpha)} · κ ${comma(p.kappa_s)} с · срок ${comma(p.deadline_ms)} мс · заполнение ≤ ${p.max_fill_ticks} такта · PTP ≤ ${comma(p.max_skew_ms)} мс · порог свежести ${comma(p.freshness_min)}`);
  }
  const tb = document.querySelector("#twinnodes tbody"); tb.innerHTML = "";
  const order = ["c0","s1","s2","s3","h1","h2","h3","h4","h5","h6"];
  const DATA = {measured:"измерено", filled:"последнее значение", partial:"часть в маске", masked:"нет данных"};
  for (const name of (tw.ok ? order : [])) { const n = tw.nodes[name]; if (!n) continue; let txt;
    if (n.role === "controller") txt = `Packet-In ${tv(n,"packet_in_rate")}/с · Flow-Mod ${tv(n,"flow_mod_rate")}/с · CPU ${tv(n,"cpu_util")} % · память ${comma(tv(n,"mem_util",1,1))} %`;
    else if (n.role === "switch") txt = `TCAM ${comma(tv(n,"tcam_util",100,2))} % · очередь ${tv(n,"queue_occupancy")} пак · сбросы ${tv(n,"buffer_overflows")}/с · возраст правил ${comma(tv(n,"rule_age",1,1))} с · конфликты ${tv(n,"priority_conflicts")} · вне политики ${tv(n,"version_divergence",100)} % · H(src) ${comma(tv(n,"src_entropy",1,2))} · новые потоки ${tv(n,"new_flow_share",100)} %`;
    else txt = `H(src) ${comma(tv(n,"src_entropy",1,2))} · H(dst) ${comma(tv(n,"dst_entropy",1,2))} бит · новые потоки ${tv(n,"new_flow_share",100)} % · SYN без ответа ${tv(n,"failed_handshake_share",100)} %`;
    const tr = document.createElement("tr"); const c = TWC[n.status] || TWC.masked;
    for (const [v, style] of [[name, ""], [`${DATA[n.status] || n.status} · ${n.present}/${n.applicable}`, `color:${c[1]}`], [txt, ""]]) {
      const td = document.createElement("td"); td.textContent = v; if (style) td.style.cssText = style; tr.append(td); }
    tb.append(tr); }
  document.getElementById("twinnote").textContent = "Состояние двойника вычисляется на этой странице по записи сборщика (" + (p.telemetry || "run.jsonl") +
    ") тем же модулем dt_catgard.twin и с теми же параметрами, что при сборке набора данных; такт показывается, когда для него пришли все сообщения, " +
    "поэтому страница идёт на 1–2 с позади реального времени. α, κ, срок и порог свежести — допущения этой реализации (в диссертации не заданы; см. README), " +
    "PTP 1 мс и два такта заполнения — из раздела 2.2. Детектор и реагирование на этой странице не запускаются.";
}
function render(s) {
  last = s;
  document.getElementById("clock").textContent = new Date(s.now*1000).toLocaleString("ru-RU", {hour12:false});
  const info = s.info || {};
  document.getElementById("ident").textContent = !s.found ? `прогон не найден: ${s.run}${s.follows ? " (жду новый прогон в runs/stand)" : ""}` :
    `прогон ${String(s.run).split("/").slice(-2).join("/")}${s.follows ? " (последний)" : ""} · коммит ${info.commit||"?"} · ${(info.ovs||"").replace("ovs-vsctl (Open vSwitch) ","OVS ")}`;
  const ph = document.getElementById("phase"); ph.className = "phase" + (s.phase === "атака" ? " attack" : "");
  ph.textContent = s.phase === "атака" && s.attack ? `атака: ${s.attack["class"]}` : s.phase;
  draw(s);
  const t = s.telemetry; const kv = document.getElementById("tel"); kv.innerHTML = "";
  const rows = t ? [["такт", t.tick], ["сообщение сборщика", hhmmss(t.timestamp) + ` (задержка ${fmt(t.delay_ms,1)} мс, ${fmt(t.age_s,1)} с назад)`],
     ["снимков от Ryu", s.ryu ? s.ryu.snapshots_sent : "Ryu не отвечает"], ["реактивных установок", s.ryu ? s.ryu.reactive_installs : "—"],
     ["связи LLDP", s.ryu ? s.ryu.links.length : "—"]] : [["телеметрия", "нет сообщений"]];
  if (s.attack) rows.push(["атака", `${s.attack["class"]}: ${(s.attack.attackers||[]).join(",")}${s.attack.victim ? " → "+s.attack.victim : ""} ` +
     Object.entries(s.attack.params||{}).filter(([k]) => ["kind","rate_pps","new_flows_per_s","exfil_mbps","dport"].includes(k)).map(([k,v]) => k+"="+v).join(" ")]);
  for (const [k,v] of rows) { const a = document.createElement("div"); a.textContent = k; const b = document.createElement("div"); b.textContent = v; kv.append(a,b); }
  const log = document.getElementById("log"); log.innerHTML = "";
  for (const e of (s.log||[]).slice().reverse()) { const d = document.createElement("div");
    d.innerHTML = `<span class="t">${e.t ? hhmmss(e.t) : ""}</span><span class="${e.text.split(" ")[0]}"></span>`;
    d.lastChild.textContent = e.text; log.append(d); }
  if (!(s.log||[]).length) log.textContent = "нет событий";
  renderTwin(s);
  const tabs = document.getElementById("tabs"); tabs.innerHTML = "";
  for (const w of ["s1","s2","s3"]) { const b = document.createElement("button"); b.textContent = w; if (w === SW) b.className = "on";
    b.onclick = () => { SW = w; tick(); }; tabs.append(b); }
  const f = s.flows || {}; document.getElementById("fcount").textContent = f.error ? (f.error.startsWith("ovs-ofctl") ? f.error : "ovs-ofctl: " + f.error) : `${s.switch}: ${f.count} правил, первые ${Math.min(f.count, (f.rules||[]).length)} по приоритету`;
  const tb = document.getElementById("flows"); tb.innerHTML = "";
  for (const r of f.rules || []) { const tr = document.createElement("tr");
    for (const [v,c] of [[r.priority,"num"],[r.table,"num"],[r.match,"mono"],[r.actions,"mono"],[r.packets,"num"],[r.idle,"num"]]) {
      const td = document.createElement("td"); td.className = c; td.textContent = v; tr.append(td); }
    tb.append(tr); }
}
async function tick() { try { const r = await fetch("/api/state?sw=" + SW, {cache:"no-store"}); render(await r.json()); } catch (e) { console.error(e); } }
tick(); setInterval(tick, 1000);
</script></body></html>
"""


def make_handler(state: State):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, code: int, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            u = urlparse(self.path)
            if u.path == "/api/state":
                sw = (parse_qs(u.query).get("sw") or ["s1"])[0]
                if sw not in ("s1", "s2", "s3") and not re.fullmatch(r"s\d{1,3}", sw):
                    sw = "s1"
                body = json.dumps(state.snapshot(sw), ensure_ascii=False).encode()
                self._send(200, body, "application/json; charset=utf-8")
            elif u.path in ("/", "/index.html"):
                self._send(200, PAGE.encode(), "text/html; charset=utf-8")
            else:
                self._send(404, b"not found", "text/plain")
    return Handler


def _repo_path(p: str) -> str:
    """A path as given if it exists from the current directory, else relative to the repository."""
    return p if os.path.isabs(p) or os.path.exists(p) else os.path.join(REPO, p)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="live view of a testbed run (http://localhost:PORT)")
    ap.add_argument("--run", default="auto",
                    help="run directory (runs/stand/s2/r07), a directory of runs to follow its newest run "
                         "(runs/stand/s2), or auto = newest run under runs/stand (default)")
    ap.add_argument("--ryu", default="http://127.0.0.1:8080", help="REST address of the Ryu app")
    ap.add_argument("--topology", default="fig3_1")
    ap.add_argument("--config", default="configs/stand.yaml",
                    help="settings of the twin (configs/stand_offline.yaml: the 2 s deadline of the offline evaluation)")
    ap.add_argument("--deadline-ms", type=float, default=None, help="override twin.deadline_ms of the config")
    ap.add_argument("--telemetry", default="run.jsonl", help="telemetry file of the run (run_replay.jsonl after a replay)")
    ap.add_argument("--at", type=float, default=None,
                    help="replay: freeze the page at this many seconds after run_start of the recorded run (--run)")
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args(argv)
    cfg = load_config(_repo_path(args.config))
    twin_cfg = cfg.twin
    if args.deadline_ms is not None:
        twin_cfg.deadline_ms = float(args.deadline_ms)
    state = State(args.run, args.ryu, args.topology, twin_cfg=twin_cfg, tick_s=cfg.telemetry.tick_ms / 1000.0,
                  config_name=args.config + (f", срок {args.deadline_ms:g} мс" if args.deadline_ms is not None else "")
                  + (f"; запись, t = {args.at:g} с от начала прогона" if args.at is not None else ""),
                  telemetry=args.telemetry, runs_root=_repo_path("runs/stand"), at=args.at)
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    print("dashboard: http://%s:%d  (run %s; twin: %s, deadline %g ms; Ctrl+C to stop)"
          % (args.host, args.port, args.run, args.config, twin_cfg.deadline_ms), flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
