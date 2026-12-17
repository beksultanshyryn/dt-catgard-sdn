"""The digital twin against the switches themselves: the state the twin held at each tick versus the
same features computed from an independent reading of the switches with ovs-ofctl at the same ticks
(ovs_truth.jsonl.gz, recorded with DTCG_OVS_TRUTH=1; stand/scripts/ovs_truth.py). Run from the
repository root with the venv active (no root needed):

    python stand/scripts/twin_vs_ovs.py runs/stand/s2/r27 [runs/stand/s2/r28 ...] [--out results/twin_vs_ovs_s2.md]
    python stand/scripts/twin_vs_ovs.py runs/stand/s2 --out results/twin_vs_ovs_s2.md   # every run that has the reading

Reference values. The Ryu app's raw snapshots (snapshots.jsonl.gz) are taken tick by tick with their
port and flow statistics replaced by the ovs-ofctl readings of the same grid point (dump-ports every
tick, dump-flows every 10th, as recorded; the time of a reading is the middle of its ovs-ofctl call).
What ovs-ofctl cannot read stays as Ryu reported it: controller counters and CPU, link delays (probe
frames), egress queue backlog and qdisc drops (tc), table misses; features that depend on it are not
compared (packet_in_rate, flow_mod_rate, cpu_util, mem_util, queue_occupancy, buffer_overflows,
delay_residual, the distribution features, the control channels). The collector's own feature code
(collector/features.py, flow tables not deferred) turns these snapshots into the reference values, so
twin and reference differ only in where the statistics came from and when.

Twins. "offline": run_replay.jsonl with configs/stand_offline.yaml (the twin of the data sets and of
every detector result); "live": run.jsonl with configs/stand.yaml (real time, 50 ms).

Reported per feature (pairs = element x tick, after the warm-up, where both have a value):
  error   median and 95th percentile of |twin - switch| / (|switch| + floor), floor = 1 % of the 95th
          percentile of |switch| of that feature; mean absolute error; correlation; for the cells the
          twin measured in that tick and for the cells it held from an earlier tick;
  lag     the shift s (0..5 ticks) for which twin(t) is closest to switch(t - s) (median abs. error);
  stale   shares of the twin's applicable cells measured in the tick / held from an earlier tick
          (fill <= 2 ticks) / masked.
Raw check: Ryu's port counters against ovs-ofctl's interpolated to the time Ryu stamped them
(ports_t, request time): the difference divided by the packet rate, i.e. how much later (+) or
earlier (-) than ports_t the switch actually read its counters.
"""
from __future__ import annotations

import argparse
import copy
import glob
import gzip
import json
import math
import os
import re
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
if os.path.join(REPO, "src") not in sys.path:
    sys.path.insert(0, os.path.join(REPO, "src"))

from dt_catgard.collector.service import CollectorService  # noqa: E402
from dt_catgard.collector.snapshot import Snapshot  # noqa: E402
from dt_catgard.config import load_config  # noqa: E402
from dt_catgard.data.build import make_topology  # noqa: E402
from dt_catgard.data.stand import read_messages, read_scenario  # noqa: E402
from dt_catgard.schema import EDGE_INDEX, NODE_INDEX, EdgeType, Role, edge_applicability, node_applicability  # noqa: E402
from dt_catgard.twin import run_twin  # noqa: E402

NODE_COMPARED = ("tcam_util", "rule_age", "priority_conflicts", "version_divergence")
EDGE_COMPARED = ("packet_rate", "byte_rate", "flow_duration", "packets_per_flow", "bytes_per_flow", "path_stretch")
FROM_FLOWS = {"tcam_util", "rule_age", "priority_conflicts", "version_divergence", "flow_duration",
              "packets_per_flow", "bytes_per_flow", "path_stretch"}
LABEL = {"tcam_util": "заполнение таблицы (tcam_util)", "rule_age": "возраст правил (rule_age)",
         "priority_conflicts": "конфликты приоритетов", "version_divergence": "расхождение с версией политики",
         "packet_rate": "пакетов/с по каналу", "byte_rate": "байт/с по каналу",
         "flow_duration": "длительность потоков канала", "packets_per_flow": "пакетов на поток",
         "bytes_per_flow": "байт на поток", "path_stretch": "растяжение пути"}

# ------------------------------------------------------------------ ovs-ofctl text
_PORT = re.compile(r"port\s+(\S+):\s+rx pkts=([^,\s]+), bytes=([^,\s]+), drop=([^,\s]+), errs=([^,\s]+)")
_PORT_TX = re.compile(r"tx pkts=([^,\s]+), bytes=([^,\s]+), drop=([^,\s]+), errs=([^,\s]+)")
ETH = {"ip": 0x0800, "tcp": 0x0800, "udp": 0x0800, "icmp": 0x0800, "arp": 0x0806, "ipv6": 0x86DD,
       "tcp6": 0x86DD, "udp6": 0x86DD, "icmp6": 0x86DD}
PROTO = {"tcp": 6, "udp": 17, "icmp": 1, "tcp6": 6, "udp6": 17, "icmp6": 58}
SPECIAL_PORTS = {"CONTROLLER": "output:controller", "IN_PORT": "output:in_port", "FLOOD": "output:flood",
                 "ALL": "output:flood", "NORMAL": "output:normal", "LOCAL": "output:local"}
STATS_KEYS = {"cookie", "duration", "table", "n_packets", "n_bytes", "idle_timeout", "hard_timeout", "idle_age",
              "hard_age", "importance", "out_port"}


def _num(v):
    if v is None or v == "?":
        return None
    try:
        return int(v)
    except ValueError:
        return None


def parse_ports(text):
    """`ovs-ofctl dump-ports` (OpenFlow 1.3) -> {port_no: counters} (LOCAL left out, "?" -> None)."""
    out, cur = {}, None
    for line in text.splitlines():
        m = _PORT.search(line)
        if m:
            name = m.group(1)
            cur = None
            if name.isdigit():
                cur = int(name)
                out[cur] = dict(port_no=cur, rx_packets=_num(m.group(2)), rx_bytes=_num(m.group(3)),
                                rx_dropped=_num(m.group(4)), rx_errors=_num(m.group(5)))
            continue
        m = _PORT_TX.search(line)
        if m and cur is not None:
            out[cur].update(tx_packets=_num(m.group(1)), tx_bytes=_num(m.group(2)), tx_dropped=_num(m.group(3)),
                            tx_errors=_num(m.group(4)))
    return out


def _ip_value(v):
    if "/" in v:
        a, m = v.split("/", 1)
        if m.isdigit():
            m = ".".join(str((0xFFFFFFFF << (32 - int(m)) >> s) & 0xFF) for s in (24, 16, 8, 0))
        return [a, m]
    return v


def ovs_match(spec):
    """Match text of dump-flows ("tcp,in_port=1,nw_src=10.0.0.1,...") -> the Ryu app's match dict."""
    m, proto_name = {}, None
    for tok in [t for t in spec.split(",") if t]:
        if "=" not in tok:
            if tok in ETH:
                m["eth_type"] = ETH[tok]
                if tok in PROTO:
                    m["ip_proto"] = PROTO[tok]
                    proto_name = tok.rstrip("6")
            continue
        k, v = tok.split("=", 1)
        if k == "in_port":
            m["in_port"] = int(v) if v.isdigit() else v
        elif k in ("dl_type", "eth_type"):
            m["eth_type"] = int(v, 16) if v.startswith("0x") else int(v)
        elif k in ("nw_src", "ip_src"):
            m["ipv4_src"] = _ip_value(v)
        elif k in ("nw_dst", "ip_dst"):
            m["ipv4_dst"] = _ip_value(v)
        elif k in ("nw_proto", "ip_proto"):
            m["ip_proto"] = int(v)
        elif k in ("tp_src", "tp_dst", "tcp_src", "tcp_dst", "udp_src", "udp_dst"):
            side = k.split("_")[1]
            p = proto_name or {6: "tcp", 17: "udp"}.get(m.get("ip_proto"), "tcp")
            m["%s_%s" % (p, side)] = int(v)
        elif k in ("dl_src", "eth_src"):
            m["eth_src"] = _ip_value(v) if "/" in v else v
        elif k in ("dl_dst", "eth_dst"):
            m["eth_dst"] = _ip_value(v) if "/" in v else v
        elif k in ("icmp_type", "icmpv4_type"):
            m["icmpv4_type"] = int(v)
        elif k in ("icmp_code", "icmpv4_code"):
            m["icmpv4_code"] = int(v)
        else:
            m[k] = int(v) if v.isdigit() else v
    return m


def ovs_actions(text):
    acts, ports = [], []
    for a in [x for x in re.split(r",(?![^(]*\))", text.strip()) if x]:
        if a.startswith("output:"):
            p = a.split(":", 1)[1]
            if p.isdigit():
                acts.append("output:%s" % p)
                ports.append(int(p))
            else:
                acts.append(SPECIAL_PORTS.get(p.split(":")[0], "output:%s" % p.lower()))
        elif a.split(":")[0] in SPECIAL_PORTS:
            acts.append(SPECIAL_PORTS[a.split(":")[0]])
        elif a.startswith("goto_table:"):
            acts.append("goto:%s" % a.split(":", 1)[1])
        elif a.startswith("meter:"):
            acts.append("meter:%s" % a.split(":", 1)[1])
        elif a == "drop":
            continue
        elif a.isdigit():
            acts.append("output:%s" % a)
            ports.append(int(a))
        else:
            acts.append(a.split(":")[0].split("(")[0].lower())
    return acts, ports


def parse_flows(text):
    """`ovs-ofctl -O OpenFlow13 dump-flows` -> rows in the collector's FlowStat order (match, priority,
    cookie, packet_count, byte_count, duration_sec, duration_nsec, idle_timeout, hard_timeout,
    table_id, actions, out_ports)."""
    rows = []
    for line in text.splitlines():
        head, sep, act = line.strip().partition(" actions=")
        if not sep:
            continue
        st, spec = {}, []
        for tok in head.split(", "):
            if "=" in tok and "," not in tok and tok.split("=", 1)[0] in STATS_KEYS:
                k, v = tok.split("=", 1)
                st[k] = v
            else:
                spec.append(tok)
        spec = ",".join(spec).split(" ")[-1]          # flags (e.g. send_flow_rem) come before the match
        prio = 32768
        parts = []
        for t in spec.split(","):
            if t.startswith("priority="):
                prio = int(t.split("=", 1)[1])
            elif t:
                parts.append(t)
        dur = float(st.get("duration", "0s").rstrip("s"))
        acts, ports = ovs_actions(act)
        rows.append([ovs_match(",".join(parts)), prio, int(st.get("cookie", "0"), 16),
                     int(st.get("n_packets", 0)), int(st.get("n_bytes", 0)), int(dur), int(round((dur % 1) * 1e9)),
                     int(st.get("idle_timeout", 0)), int(st.get("hard_timeout", 0)), int(st.get("table", 0)),
                     acts, ports])
    return rows


# ------------------------------------------------------------------ inputs
def run_dirs(paths):
    out = []
    for p in paths:
        if os.path.exists(os.path.join(p, "ovs_truth.jsonl.gz")):
            out.append(p.rstrip("/"))
        else:
            out += sorted((os.path.dirname(s) for s in glob.glob(os.path.join(p, "*", "ovs_truth.jsonl.gz"))),
                          key=lambda d: (len(os.path.basename(d)), os.path.basename(d)))
    return out


def truth_ticks(path):
    """Yields (k, {switch: {"ports": (t_mid, text) , "flows": (t_mid, text)}}) in grid order."""
    cur_k, cur = None, {}
    with gzip.open(path, "rt") as fh:
        head = json.loads(fh.readline())
        for line in fh:
            d = json.loads(line)
            if "k" not in d:
                continue
            if d["k"] != cur_k:
                if cur_k is not None:
                    yield cur_k, cur, head
                cur_k, cur = d["k"], {}
            if d.get("rc") == 0:
                cur.setdefault(d["sw"], {})[d["what"]] = (0.5 * (d["t0"] + d["t1"]), d["text"])
    if cur_k is not None:
        yield cur_k, cur, head


def ryu_snapshots(path):
    with gzip.open(path, "rt") as fh:
        for line in fh:
            if line.strip():
                d = json.loads(line)
                yield d["snapshot"]


def truth_messages(run, topo, switches, out_port_stats):
    """Reference messages (by tick) from the ovs-ofctl readings, through the collector's feature code.
    Also fills out_port_stats with (switch, port) -> [(t_mid, tx_packets, rx_packets)] for the raw check."""
    svc = CollectorService(topo, tick_s=0.1, scenario_path=os.path.join(run, "scenario.jsonl"),
                           timestamp_mode="grid", defer_flows=False)
    msgs = {}
    ryu_it = ryu_snapshots(os.path.join(run, "snapshots.jsonl.gz"))
    ryu, nxt = None, next(ryu_it, None)
    n_flows = 0
    for k, readings, _head in truth_ticks(os.path.join(run, "ovs_truth.jsonl.gz")):
        for sw, r in readings.items():
            if "ports" in r:
                t_mid, text = r["ports"]
                for p, c in parse_ports(text).items():
                    out_port_stats[(sw, p)].append((t_mid, c.get("tx_packets"), c.get("rx_packets")))
        while nxt is not None and int(nxt["tick"]) <= k:
            ryu, nxt = nxt, next(ryu_it, None)
        if ryu is None or any("ports" not in readings.get(s, {}) for s in switches):
            continue
        snap = {kk: v for kk, v in ryu.items() if kk != "switches"}
        snap.update(tick=k, seq=k, timestamp=k * 0.1,
                    collected_at=max(r[x][0] for r in readings.values() for x in r))
        sws = []
        for sw in ryu["switches"]:
            r = readings.get(sw["name"], {})
            new = {kk: v for kk, v in sw.items() if kk not in ("ports", "ports_t", "flows", "flows_of", "flows_t",
                                                                 "flows_reply_ms", "table", "table_t", "misses",
                                                                 "misses_tail")}
            if "ports" in r:
                t_mid, text = r["ports"]
                ports = []
                for p, c in sorted(parse_ports(text).items()):
                    c = dict(c)
                    c.update(queue_len=None, qdisc_drops=None)
                    ports.append(c)
                new["ports"], new["ports_t"] = ports, t_mid
            if "flows" in r:
                t_mid, text = r["flows"]
                rows = parse_flows(text)
                new["flows"], new["flows_t"], new["misses"] = rows, t_mid, []
                new["table"] = {"active_count": len(rows), "max_entries": (sw.get("table") or {}).get("max_entries")}
                n_flows += 1
            sws.append(new)
        snap["switches"] = sws
        s = Snapshot.from_dict(snap)
        svc._follow_scenario(float(s.timestamp))
        m = svc._message(s, float(snap["collected_at"]))
        svc.features.finish()
        if m is not None:
            msgs[int(m.tick)] = m
    return msgs, n_flows


def twin_states(run, topo, telemetry, cfg):
    """Twin records by tick and, per tick, the values of the message accepted for that very tick."""
    events = read_scenario(os.path.join(run, "scenario.jsonl"))
    t0 = [e["t"] for e in events if e["event"] == "run_start"][0]
    warm = [e["t"] for e in events if e["event"] == "warmup_end"]
    msgs = read_messages(os.path.join(run, telemetry))
    for m in msgs:
        m.timestamp -= t0
        m.received_at -= t0
    n_ticks = max(m.tick for m in msgs) + 1
    recs = run_twin(topo, cfg.twin, msgs, n_ticks, tick_s=cfg.telemetry.tick_ms / 1000.0)
    own = {m.tick: m for m in msgs}
    first = int(math.ceil((warm[0] - t0) / 0.1)) if warm else 0
    return recs, own, first


# ------------------------------------------------------------------ comparison
TWINS = (("offline", "run_replay.jsonl", "configs/stand_offline.yaml"),
         ("live", "run.jsonl", "configs/stand.yaml"))


def _new_acc():
    return {f: dict(meas=[], held=[], tr_scale=[], shift=defaultdict(list), status=np.zeros(3, np.int64))
            for f in NODE_COMPARED + EDGE_COMPARED}


def compare_run(run, max_shift=5):
    """Reference values of one run, compared with every twin of TWINS whose telemetry the run has.
    Returns ({twin: accumulators}, raw time offsets in ms, run info)."""
    cfgs = {c: load_config(os.path.join(REPO, c)) for _, _, c in TWINS}
    accs = {name: _new_acc() for name, _, _ in TWINS}
    raw = []
    topo_name = "fig3_1"
    for e in read_scenario(os.path.join(run, "scenario.jsonl")):
        if e.get("event") == "run_start" and e.get("topology"):
            topo_name = e["topology"]
    topo = make_topology(topo_name)
    switches = [n for n, r in zip(topo.node_names, topo.roles) if r is Role.SWITCH]
    port_series = defaultdict(list)
    truth, n_flows = truth_messages(run, topo, switches, port_series)
    node_app = node_applicability(topo.roles)
    edge_app = edge_applicability(topo.edge_types)
    sw_idx = np.array([r is Role.SWITCH for r in topo.roles])
    data_e = np.array([t is EdgeType.DATA for t in topo.edge_types])
    n_twin = None
    for name, tel, conf in TWINS:
        if not os.path.exists(os.path.join(run, tel)):
            continue
        recs, own, first = twin_states(run, topo, tel, cfgs[conf])
        n_twin = len(recs) - first if n_twin is None else n_twin
        acc = accs[name]
        for t in range(first, len(recs)):
            r = recs[t]
            msg = own.get(t) if r.status == "ok" else None
            for kind, names, x, mask, app, sel in (
                    ("node", NODE_COMPARED, r.node_x, r.node_mask, node_app, sw_idx),
                    ("edge", EDGE_COMPARED, r.edge_x, r.edge_mask, edge_app, data_e)):
                idx = NODE_INDEX if kind == "node" else EDGE_INDEX
                for f in names:
                    j = idx[f]
                    cells = np.where(sel & app[:, j])[0]
                    if not len(cells):
                        continue
                    if msg is not None:
                        own_v = (msg.node_values if kind == "node" else msg.edge_values)[cells, j]
                    else:
                        own_v = np.full(len(cells), np.nan)
                    measured = mask[cells, j] & np.isfinite(own_v)
                    held = mask[cells, j] & ~measured
                    a = acc[f]
                    a["status"] += [int(measured.sum()), int(held.sum()), int((~mask[cells, j]).sum())]
                    for s in range(0, max_shift + 1):
                        tm = truth.get(t - s)
                        if tm is None:
                            continue
                        tv = (tm.node_values if kind == "node" else tm.edge_values)[cells, j]
                        ok = mask[cells, j] & np.isfinite(tv)
                        if not ok.any():
                            continue
                        a["shift"][s].append(np.abs(x[cells, j][ok] - tv[ok]))
                        if s == 0:
                            a["tr_scale"].append(np.abs(tv[ok]))
                            a["meas"].append(np.stack([x[cells, j][ok & measured], tv[ok & measured]]))
                            a["held"].append(np.stack([x[cells, j][ok & held], tv[ok & held]]))
    info = (os.path.basename(run), len(truth), n_flows, n_twin or 0)
    # raw check: Ryu's port counters vs ovs-ofctl at Ryu's ports_t
    series = {k: (np.array([v[0] for v in ser]), ser) for k, ser in port_series.items()}
    for snap in ryu_snapshots(os.path.join(run, "snapshots.jsonl.gz")):
        for sw in snap["switches"]:
            pt = sw.get("ports_t")
            if pt is None or not sw.get("ports"):
                continue
            for p in sw["ports"]:
                got = series.get((sw["name"], int(p["port_no"])))
                if got is None or p.get("tx_packets") is None:
                    continue
                ts, ser = got
                i = int(np.searchsorted(ts, pt))
                if i == 0 or i >= len(ts) or ts[i] - ts[i - 1] > 0.25 or ser[i][1] is None or ser[i - 1][1] is None:
                    continue
                rate = (ser[i][1] - ser[i - 1][1]) / (ts[i] - ts[i - 1])
                if rate < 50:          # too few packets to time the reading
                    continue
                interp = ser[i - 1][1] + rate * (pt - ts[i - 1])
                raw.append((p["tx_packets"] - interp) / rate * 1000.0)
    return accs, raw, info


def _merge(dst, src):
    for f, a in src.items():
        d = dst[f]
        for key in ("meas", "held", "tr_scale"):
            d[key].extend(a[key])
        for s, v in a["shift"].items():
            d["shift"][s].extend(v)
        d["status"] += a["status"]


def compare(runs, max_shift=5, jobs=1):
    """compare_run for every run (``jobs`` runs at a time in separate processes: the runs are independent),
    merged in the order of ``runs`` -- the same result as one run after another.
    Returns ({twin: accumulators}, raw time offsets in ms, per-run info)."""
    accs = {name: _new_acc() for name, _, _ in TWINS}
    raw, info = [], []
    jobs = max(1, min(int(jobs), len(runs)))
    if jobs > 1:
        import functools
        import multiprocessing
        with multiprocessing.Pool(jobs) as pool:
            results = list(pool.imap(functools.partial(compare_run, max_shift=max_shift), runs))
    else:
        results = (compare_run(run, max_shift) for run in runs)
    for run_accs, run_raw, run_info in results:
        for name in accs:
            _merge(accs[name], run_accs[name])
        raw.extend(run_raw)
        info.append(run_info)
    return accs, np.array(raw), info


def summarize(acc, twin_name, cfg_path):
    lines = [f"### Двойник «{twin_name}» ({cfg_path})", ""]
    lines.append("Пары — элемент × такт после прогрева, где есть и значение двойника, и эталон с коммутатора; "
                 "относительная ошибка — |двойник − коммутатор| / (|коммутатор| + 1 % 95-го перцентиля |коммутатор|); "
                 "«измеренные» — значение пришло в сообщении этого такта, «удержанные» — двойник держит значение "
                 "предыдущего такта (не дольше 2); лучший сдвиг s — при нём двойник(t) ближе всего к коммутатору(t − s).")
    lines.append("")
    lines.append("| Признак | пар | MAE | отн. ошибка: медиана / 95-й перц. (измеренные в такте) | то же (удержанные) | "
                 "корреляция | лучший сдвиг, тактов | ячеек: измерено / удержано / маска, % |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for f in NODE_COMPARED + EDGE_COMPARED:
        a = acc[f]
        st = a["status"]
        tot = st.sum()
        if not a["tr_scale"]:
            lines.append(f"| {LABEL[f]} | 0 | — | — | — | — | — | " +
                         ("%.0f / %.0f / %.0f" % tuple(100.0 * st / tot) if tot else "—") + " |")
            continue
        scale = np.concatenate(a["tr_scale"])
        floor = 0.01 * float(np.percentile(scale, 95)) + 1e-12
        cells = []
        allpairs = []
        for part in ("meas", "held"):
            arr = np.concatenate(a[part], axis=1) if a[part] else np.zeros((2, 0))
            allpairs.append(arr)
            if arr.shape[1]:
                rel = np.abs(arr[0] - arr[1]) / (np.abs(arr[1]) + floor)
                cells.append("%.1f %% / %.1f %% (%d)" % (100 * np.median(rel), 100 * np.percentile(rel, 95), arr.shape[1]))
            else:
                cells.append("—")
        pairs = np.concatenate(allpairs, axis=1)
        mae = float(np.mean(np.abs(pairs[0] - pairs[1]))) if pairs.shape[1] else float("nan")
        r = float(np.corrcoef(pairs[0], pairs[1])[0, 1]) if pairs.shape[1] > 2 and np.std(pairs[0]) > 0 \
            and np.std(pairs[1]) > 0 else float("nan")
        med = {s: float(np.median(np.concatenate(v))) for s, v in a["shift"].items() if v}
        best = min(med, key=med.get) if med else None
        lines.append("| %s | %d | %.4g | %s | %s | %s | %s | %.0f / %.0f / %.0f |" % (
            LABEL[f], pairs.shape[1], mae, cells[0], cells[1], "—" if math.isnan(r) else "%.3f" % r,
            "—" if best is None else "%d" % best, *(100.0 * st / tot)))
    lines.append("")
    return lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("paths", nargs="+", help="run directories with ovs_truth.jsonl.gz, or series directories")
    ap.add_argument("--max-shift", type=int, default=5)
    ap.add_argument("--jobs", type=int, default=min(8, max(1, (os.cpu_count() or 2) // 2)),
                    help="runs processed at a time (separate processes; default: half the CPUs, at most 8)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    runs = run_dirs(args.paths)
    if not runs:
        print("no run with ovs_truth.jsonl.gz under", " ".join(args.paths))
        return 1
    out = ["# Двойник против коммутаторов (ovs-ofctl)", ""]
    accs, raw_all, info = compare(runs, args.max_shift, args.jobs)
    out.append("Прогоны (тактов с эталоном, из них с таблицами потоков; тактов двойника после прогрева): " +
               ", ".join("%s (%d, %d; %d)" % i for i in info) + ".")
    out.append("")
    for name, tel, cfg_path in TWINS:
        if any(a["status"].sum() for a in accs[name].values()):
            out += summarize(accs[name], name, cfg_path)
    if len(raw_all):
        out += ["### Счётчики портов: Ryu против ovs-ofctl", "",
                "Разница счётчика tx_packets из снимка Ryu и ovs-ofctl в момент, которым Ryu пометил статистику "
                "(время запроса), делённая на скорость пакетов: насколько позже (+) или раньше (−) коммутатор "
                "на самом деле прочитал счётчики. %d сравнений (порты с > 50 пакетов/с): медиана %.1f мс, "
                "5–95-й перцентили %.1f…%.1f мс." % (len(raw_all), float(np.median(raw_all)),
                                                     float(np.percentile(raw_all, 5)), float(np.percentile(raw_all, 95))), ""]
    out += ["Что не сравнивается и почему: ovs-ofctl не видит счётчиков контроллера (Packet-In, Flow-Mod, CPU, память), "
            "задержек каналов (их меряют пробные кадры Ryu), очередей и сбросов qdisc (tc) и промахов таблицы "
            "(их считает контроллер по Packet-In); признаки, которые от них зависят, здесь не сравниваются.", ""]
    text = "\n".join(out) + "\n"
    print(text)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
