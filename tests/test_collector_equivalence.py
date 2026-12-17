"""The faster FeatureCollector (October 2026) against the previous implementation (tests/reference_features.py,
commit 2ba6dcb): on randomly generated snapshot streams with the awkward cases (rules re-installed, counters
reset, duplicate keys, shared cookies, masked and unhashable matches, goto rules, rules without in_port,
unknown addresses and ports, port and address maps changing, policy versions, table misses, flow tables
missing or late, flows as objects and as short rows, two tables queued before one finish) every message
must be the same bit for bit, in deferred and in direct mode, with flow tables as FlowStat objects and as
compact rows."""
import copy
import os
import random
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import reference_features as REF  # noqa: E402
from of_encode import flows_of  # noqa: E402

from dt_catgard.collector import features as NEW  # noqa: E402
from dt_catgard.collector.inventory import assign_ports, host_addresses, topology_from_args  # noqa: E402
from dt_catgard.collector.snapshot import (KIND_BASELINE, Snapshot, make_cookie, policy_cookie,  # noqa: E402
                                           reactive_cookie, rule_signature)
from dt_catgard.schema import EDGE_INDEX as EI  # noqa: E402
from dt_catgard.topology import Topology  # noqa: E402

GRID0 = 17_000_000_000


def _row(r):
    return [r["match"], r["prio"], r["cookie"], r["pc"], r["bc"], int(r["dur"]), int(round((r["dur"] % 1) * 1e9)),
            r["idle"], 0, r["table"], list(r["actions"]), list(r["out"])]


def gen_stream(topo: Topology, n_ticks: int, seed: int):
    """JSON documents (dicts) of a snapshot stream with churn and the awkward cases."""
    rng = random.Random(seed)
    sws = topo.switches
    ports = assign_ports(topo)
    addrs = {h: ip for h, (ip, _) in host_addresses(topo).items()}
    ips = list(addrs.values()) + ["10.9.9.9", "192.168.1.5"]          # two addresses of no host
    rules = {s: [] for s in sws}
    port_ctr = {s: {p: [0] * 8 for p in ports[s].values()} for s in sws}
    ctl = {s: [0, 0, 0, 0] for s in sws}
    counter = [0]
    host_ip = dict(addrs)
    swapped = []

    def new_rule(s, kind=None):
        counter[0] += 1
        c = counter[0]
        plist = list(ports[s].values()) + [99]                   # 99: a port the collector does not know
        kind = kind or rng.choice(["tcp"] * 6 + ["udp"] * 2 + ["icmp", "masked", "cookie0", "goto", "dup", "arp"])
        table, prio, idle = 0, 10, 10
        out = [rng.choice(plist)]
        actions = ["output:%d" % out[0]]
        cookie = reactive_cookie(c, rng.random() < 0.5)
        if kind in ("tcp", "udp", "icmp", "goto"):
            src, dst = rng.sample(ips, 2) if rng.random() < 0.95 else (ips[0], ips[0])
            proto = {"tcp": 6, "udp": 17, "icmp": 1, "goto": 6}[kind]
            m = {"in_port": rng.choice(plist), "eth_type": 2048, "ip_proto": proto, "ipv4_src": src, "ipv4_dst": dst}
            if proto == 6:
                m.update(tcp_src=rng.choice([40000, 40001, 80]), tcp_dst=rng.choice([80, 443, 40000]))
            elif proto == 17:
                m.update(udp_src=rng.randint(1024, 1030), udp_dst=53)
            if rng.random() < 0.1:
                m.pop("in_port")
            if kind == "goto":
                actions, out = ["goto:1"], []
            elif rng.random() < 0.05:
                actions, out = [], []                                # drop
            elif rng.random() < 0.05:
                actions, out = ["output:controller"], []
            if rng.random() < 0.1:
                table = 1
        elif kind == "masked":
            v = rng.choice(["10.0.0.0/24", ["10.0.0.0", "255.255.255.0"], "10.0.0.0/255.255.0.0", "10.0.0.1/32"])
            m = {"eth_type": 2048, "ipv4_src": v, "ipv4_dst": rng.choice(ips)}
            prio = rng.choice([10, 20])
            cookie = policy_cookie(1, c % 100)
        elif kind == "cookie0":                                      # shared (table, priority, cookie)
            m = {"eth_type": 2048, "ipv4_dst": rng.choice(ips)}
            prio, cookie, idle = 100, 0, 0
        elif kind == "arp":
            m, prio, cookie, idle, actions, out = {"eth_type": 2054}, 5, make_cookie(KIND_BASELINE, c), 0, \
                ["output:controller"], []
        else:                                                        # dup: same key, other cookie
            if not rules[s]:
                return new_rule(s, "tcp")
            o = rng.choice(rules[s])
            m, prio, table = dict(o["match"]), o["prio"], o["table"]
        return dict(match=m, prio=prio, cookie=cookie, pc=0, bc=0, dur=rng.choice([0.0, 0.05, 0.2]), idle=idle,
                    table=table, actions=actions, out=out, active=rng.random() < 0.7)

    for s in sws:
        rules[s].append(dict(match={}, prio=0, cookie=make_cookie(KIND_BASELINE, 0), pc=0, bc=0, dur=5.0, idle=0,
                             table=0, actions=["output:controller"], out=[], active=False))
        for _ in range(rng.randint(15, 40)):
            rules[s].append(new_rule(s))
    approved = sorted({rule_signature(s, r["match"], r["prio"], r["actions"])
                       for s in sws for r in rules[s] if rng.random() < 0.5})
    docs = []
    for k in range(n_ticks):
        if k == 70 and len(topo.switches) > 1:
            # LLDP reports a link on the port of a host: rules out of that port now carry another edge
            a = next(x for x in sws if any(n in sws for n in ports[x]) and any(n not in sws for n in ports[x]))
            nb = next(n for n in ports[a] if n in sws)
            swapped.append((a, nb, next(p for n, p in ports[a].items() if n not in sws)))
        if k == 140:                                                 # a host takes an address rules use
            h0 = sorted(host_ip)[0]
            host_ip[h0] = "10.9.9.9"
        sw_docs = []
        for i, s in enumerate(sws):
            # churn
            for _ in range(rng.choice([0, 0, 1, 2, 3, 6])):
                rules[s].append(new_rule(s))
            for _ in range(rng.choice([0, 0, 1, 2])):
                if len(rules[s]) > 2:
                    rules[s].pop(rng.randrange(1, len(rules[s])))
            if rng.random() < 0.1 and len(rules[s]) > 2:             # re-installed: counters and duration reset
                r = rules[s][rng.randrange(1, len(rules[s]))]
                r.update(pc=0, bc=0, dur=0.0)
            for r in rules[s]:
                r["dur"] += 0.1
                if r["active"] and rng.random() < 0.8:
                    d = rng.randint(1, 30)
                    r["pc"] += d
                    r["bc"] += d * rng.randint(60, 1500)
                if rng.random() < 0.02:
                    r["active"] = not r["active"]
            ctl[s][0] += rng.randint(0, 50)
            ctl[s][1] += rng.randint(0, 5000)
            ctl[s][2] += rng.randint(0, 20)
            ctl[s][3] += rng.randint(0, 2000)
            plist = []
            for p, c in port_ctr[s].items():
                for j in range(8):
                    c[j] += rng.randint(0, 100)
                plist.append({"port_no": p, "rx_packets": c[0], "tx_packets": c[1], "rx_bytes": c[2] * 90,
                              "tx_bytes": c[3] * 90, "rx_dropped": 0, "tx_dropped": c[4] // 50, "rx_errors": 0,
                              "tx_errors": 0, "queue_len": rng.choice([None, 0, 3]),
                              "qdisc_drops": rng.choice([None, c[5] // 30])})
            d = {"name": s, "dpid": i + 1, "connected": not (k == 50 and i == 0),
                 "packet_in": ctl[s][0], "packet_in_bytes": ctl[s][1], "flow_mod": ctl[s][2],
                 "flow_mod_bytes": ctl[s][3], "echo_rtt_ms": round(rng.uniform(0.2, 2.0), 3),
                 "table": {"active_count": len(rules[s]), "max_entries": rng.choice([None, 20000, 1 << 32])},
                 "ports": plist if rng.random() < 0.97 else None}
            if ((k + i) % 3 == 0 or k % 10 == 0) and rng.random() < 0.95:     # every 10th tick: all tables
                rows = []
                for r in rules[s]:
                    x = rng.random()
                    if x < 0.03:                                     # as a JSON object
                        rows.append(dict(match=r["match"], priority=r["prio"], cookie=r["cookie"],
                                         packet_count=r["pc"], byte_count=r["bc"], duration_sec=int(r["dur"]),
                                         duration_nsec=int(round((r["dur"] % 1) * 1e9)), idle_timeout=r["idle"],
                                         table_id=r["table"], actions=list(r["actions"]), out_ports=list(r["out"])))
                    elif x < 0.05 and not r["out"]:                  # short row (out_ports left out)
                        rows.append(_row(r)[:11])
                    else:
                        rows.append(_row(r))
                if rng.random() < 0.03 and len(rows) > 3:            # the same rule reported twice
                    rows.append(copy.deepcopy(rows[2]))
                d["flows"] = copy.deepcopy(rows)
                d["flows_t"] = (GRID0 + k) * 0.1 - (0.1 if rng.random() < 0.1 else 0.0)
                ms = [[rng.choice(ips), rng.choice(ips), rng.randint(0, 5)] for _ in range(rng.choice([0, 0, 1, 3]))]
                d["misses"] = ms
                d["misses_tail"] = [rng.randint(1, 20), rng.randint(1, 50)] if rng.random() < 0.2 else None
            sw_docs.append(d)
        links = []
        for (u, v, t, _) in topo.directed:
            if u in sws and v in sws:
                pu, pv = ports[u][v], ports[v][u]
                for a, nb, hp in swapped:
                    if (u, v) == (a, nb):
                        pu = hp
                links.append({"src": u, "src_port": pu, "dst": v, "dst_port": pv,
                              "delay_ms": rng.choice([None, round(rng.uniform(0.5, 3.0), 3)])})
        links.append({"src": "x9", "src_port": 1, "dst": sws[0], "dst_port": 77, "delay_ms": 1.0})   # unknown node
        hosts = None
        if k % 50 == 0 or k == 141:
            hosts = [{"name": h, "mac": "00:00:00:00:00:%02x" % (j + 1), "ipv4": host_ip[h],
                      "switch": topo.attached_switch(h), "port": ports[topo.attached_switch(h)][h]}
                     for j, h in enumerate(sorted(host_ip))]
        version = 1 if k < 100 else 2
        appr = approved if version == 1 else approved[: len(approved) // 2]
        digest = "d%d" % version
        docs.append({"format": "dtcg-snapshot-1", "seq": k, "tick": GRID0 + k, "timestamp": (GRID0 + k) * 0.1,
                     "interval_s": 0.1, "collected_at": (GRID0 + k) * 0.1 + 0.02,
                     "controller": {"name": "c0", "cpu_percent": rng.uniform(1, 90), "mem_percent": 3.0},
                     "switches": sw_docs, "links": links, "hosts": hosts,
                     "policy": {"version": version, "digest": digest,
                                "approved": appr if (k % 50 == 0 or k == 100) else None}})
    return docs


def run(module, topo, docs, raw_flows, defer, skip_finish=(), flow_workers=0):
    extra = {"flow_workers": flow_workers} if flow_workers else {}
    col = module.FeatureCollector(topo, tick_s=0.1, timestamp_mode="grid", defer_flows=defer,
                                  origin=(GRID0 - 1) * 0.1, warmup_s=5.0, **extra)
    out = []
    try:
        for i, d in enumerate(docs):
            snap = Snapshot.from_dict(copy.deepcopy(d), raw_flows=raw_flows)
            msg = col.update(snap, received_at=float(d["collected_at"]))
            out.append(msg)
            if defer and i not in skip_finish:
                col.finish()
    finally:
        if hasattr(col, "close"):
            col.close()
    return out


def assert_same(ref, new):
    assert len(ref) == len(new)
    for a, b in zip(ref, new):
        assert (a.seq, a.tick, a.timestamp, a.received_at) == (b.seq, b.tick, b.timestamp, b.received_at)
        assert a.node_values.tobytes() == b.node_values.tobytes(), \
            "tick %d node values differ: %s" % (a.tick, np.argwhere(~((a.node_values == b.node_values) |
                                                                      (np.isnan(a.node_values) & np.isnan(b.node_values)))))
        assert a.edge_values.tobytes() == b.edge_values.tobytes(), \
            "tick %d edge values differ: %s" % (a.tick, np.argwhere(~((a.edge_values == b.edge_values) |
                                                                      (np.isnan(a.edge_values) & np.isnan(b.edge_values)))))
        assert a.meta == b.meta


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("defer", [True, False])
@pytest.mark.parametrize("raw_flows", [True, False])
def test_same_messages_fig3_1(seed, defer, raw_flows):
    topo = Topology.fig3_1()
    docs = gen_stream(topo, 230, seed)          # > 64 flow tables per switch: the parse cache is pruned
    skip = {30, 31, 90} if defer else ()        # two tables of a switch queued before one finish()
    ref = run(REF, topo, docs, raw_flows=False, defer=defer, skip_finish=skip)
    new = run(NEW, topo, docs, raw_flows=raw_flows, defer=defer, skip_finish=skip)
    assert_same(ref, new)
    # the stream exercised the flow features (not only NaN), path stretch included
    ev = np.stack([m.edge_values for m in new])
    assert np.isfinite(ev).sum() > 1000
    assert (np.nan_to_num(ev[:, :, EI["path_stretch"]], nan=1.0) > 1.0).any()


def test_same_messages_scaled():
    topo = topology_from_args("scaled_10x50", None, None)
    docs = gen_stream(topo, 90, 7)
    ref = run(REF, topo, docs, raw_flows=False, defer=True)
    new = run(NEW, topo, docs, raw_flows=True, defer=True)
    assert_same(ref, new)


def test_conflict_counter_matches_reference():
    rng = random.Random(3)
    fields = ["in_port", "eth_type", "ip_proto", "ipv4_src", "ipv4_dst", "tcp_dst"]
    for _ in range(200):
        rules = []
        for _ in range(rng.randint(0, 30)):
            m = {f: rng.choice([1, 2, 6, 17, "10.0.0.1", "10.0.0.2", "10.0.0.0/24", ["10.0.0.0", "255.0.0.0"]])
                 for f in rng.sample(fields, rng.randint(0, 4))}
            rules.append((rng.choice([0, 1]), rng.choice([10, 20]), m, rng.choice(["a", "b", "c"])))
        assert NEW.count_priority_conflicts(rules) == REF.count_priority_conflicts(rules)


# ------------------------------------------------------- flow tables as OpenFlow entries (format 2)
def _ryu_forms(docs):
    """The stream with every flow table as full rows in the forms the Ryu app sends (masked values as
    [value, mask] instead of the a.b.c.d/n text the generator also uses)."""
    from dt_catgard.collector.snapshot import flow_row

    def mask(v):
        if isinstance(v, str) and "/" in v:
            a, n = v.split("/")
            if "." in n:
                return [a, n]
            bits = (0xFFFFFFFF << (32 - int(n))) & 0xFFFFFFFF
            return [a, ".".join(str(bits >> s & 255) for s in (24, 16, 8, 0))]
        return v
    out = copy.deepcopy(docs)
    for d in out:
        for sw in d["switches"]:
            if "flows" in sw:
                rows = [flow_row(f) for f in sw["flows"]]
                sw["flows"] = [[{k: mask(v) for k, v in r[0].items()}] + r[1:] for r in rows]
    return out


def _as_binary(docs):
    out = copy.deepcopy(docs)
    for d in out:
        d["format"] = "dtcg-snapshot-2"
        for sw in d["switches"]:
            if "flows" in sw:
                sw["flows_of"] = flows_of(sw.pop("flows"))
    return out


@pytest.mark.parametrize("defer", [True, False])
def test_binary_flow_tables_give_the_same_messages(defer):
    """Flow tables sent as OpenFlow entries (format 2, decoded by ofbin) give the messages of the same
    tables sent as JSON rows, bit for bit; also after a JSON round trip of the snapshot (raw recording)."""
    from dt_catgard.collector.snapshot import OFTable
    topo = Topology.fig3_1()
    docs = _ryu_forms(gen_stream(topo, 230, 4))
    binary = _as_binary(docs)
    skip = {30, 31, 90} if defer else ()
    a = run(NEW, topo, docs, raw_flows=True, defer=defer, skip_finish=skip)
    b = run(NEW, topo, binary, raw_flows=True, defer=defer, skip_finish=skip)
    assert_same(a, b)
    assert np.isfinite(np.stack([m.edge_values for m in b])).sum() > 1000
    # what a raw recording and its replay do with a format-2 snapshot
    snap = Snapshot.from_dict(copy.deepcopy(binary[10]), raw_flows=True)
    tables = [s.flows for s in snap.switches if s.flows is not None]
    assert tables and all(type(t) is OFTable for t in tables)
    assert len(tables[0]) == len(docs[10]["switches"][[s.name for s in snap.switches].index(
        next(s.name for s in snap.switches if s.flows is not None))]["flows"])
    again = Snapshot.from_dict(snap.to_dict(), raw_flows=True)
    assert again.to_dict() == snap.to_dict() and again.format == "dtcg-snapshot-2"
    objs = Snapshot.from_dict(copy.deepcopy(binary[10]), raw_flows=False)
    assert [len(s.flows) for s in objs.switches if s.flows is not None] == [len(t) for t in tables]


def test_binary_flow_tables_scaled():
    topo = topology_from_args("scaled_10x50", None, None)
    docs = _ryu_forms(gen_stream(topo, 90, 8))
    assert_same(run(NEW, topo, docs, raw_flows=True, defer=True),
                run(NEW, topo, _as_binary(docs), raw_flows=True, defer=True))


# ------------------------------------------- flow tables in worker processes (flow_workers)
def test_flow_workers_give_the_same_messages():
    """Deferred flow tables processed by worker processes give the messages of the reference
    implementation bit for bit: fig. 3.1 with two workers (two switches share one) and three (one each),
    rows in every form the stream has, two tables of a switch queued before one finish()."""
    topo = Topology.fig3_1()
    docs = gen_stream(topo, 230, 5)
    skip = {30, 31, 90}
    ref = run(REF, topo, docs, raw_flows=False, defer=True, skip_finish=skip)
    for k in (2, 3):
        assert_same(ref, run(NEW, topo, docs, raw_flows=True, defer=True, skip_finish=skip, flow_workers=k))


def test_flow_workers_binary_tables_and_scaled():
    """The same with flow tables as OpenFlow entries (decoded by the workers) and on scaled_10x50 with four
    workers (the switches of one poll turn on different workers)."""
    topo = Topology.fig3_1()
    docs = _as_binary(_ryu_forms(gen_stream(topo, 230, 6)))
    skip = {40, 41}
    assert_same(run(NEW, topo, docs, raw_flows=True, defer=True, skip_finish=skip),
                run(NEW, topo, docs, raw_flows=True, defer=True, skip_finish=skip, flow_workers=2))
    topo = topology_from_args("scaled_10x50", None, None)
    docs = gen_stream(topo, 90, 9)
    assert_same(run(REF, topo, docs, raw_flows=False, defer=True),
                run(NEW, topo, docs, raw_flows=True, defer=True, flow_workers=4))


def test_flow_worker_error_reaches_the_collector():
    """An error in a worker (here a flow table shorter than one entry) is raised by finish(), with its
    traceback."""
    import base64
    topo = Topology.fig3_1()
    docs = _as_binary(_ryu_forms(gen_stream(topo, 12, 1)))
    k = next(i for i, d in enumerate(docs) if i > 3 and any("flows_of" in sw for sw in d["switches"]))
    for sw in docs[k]["switches"]:
        if "flows_of" in sw:
            sw["flows_of"] = base64.b64encode(b"\x00\x60" + b"\x00" * 40).decode("ascii")
    col = NEW.FeatureCollector(topo, tick_s=0.1, timestamp_mode="grid", defer_flows=True,
                               origin=(GRID0 - 1) * 0.1, warmup_s=5.0, flow_workers=2)
    try:
        with pytest.raises(RuntimeError, match="flow worker .* failed(.|\n)*flow-stats entr"):
            for d in docs:
                col.update(Snapshot.from_dict(copy.deepcopy(d), raw_flows=True), received_at=float(d["collected_at"]))
                col.finish()
    finally:
        col.close()
