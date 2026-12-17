"""The testbed's Ryu app (stand/ryu_app/dtcg_ryu.py) driven without switches: fake datapaths,
OpenFlow statistics replies built byte by byte and parsed by Ryu itself, snapshots taken from the
UDP socket. Needs Ryu (the Ryu venv; skipped elsewhere):

    ~/ryu-venv/bin/pip install pytest && ~/ryu-venv/bin/python -m pytest tests/test_stand_ryu_app.py

Checks that the flow-table cache (DTCG_FLOW_CACHE) leaves every snapshot byte for byte as it was.
"""
import json
import os
import random
import re
import socket
import struct
import sys
import zlib

import pytest

pytest.importorskip("ryu.app.wsgi")
pytest.importorskip("ryu.ofproto.ofproto_v1_3_parser")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stand", "ryu_app"))
import dtcg_common as C  # noqa: E402
import dtcg_fastof as F  # noqa: E402

N_SW, HOSTS_PER_SW = 3, 4


def inventory():
    sw = {"s%d" % i: {"dpid": i, "ports": {}} for i in range(1, N_SW + 1)}
    links, hosts = [], {}
    for i in range(1, N_SW):                      # a line s1 - s2 - s3
        a, b = "s%d" % i, "s%d" % (i + 1)
        pa, pb = len(sw[a]["ports"]) + 1, len(sw[b]["ports"]) + 1
        sw[a]["ports"][str(pa)] = b
        sw[b]["ports"][str(pb)] = a
        links.append({"src": a, "src_port": pa, "dst": b, "dst_port": pb})
    k = 0
    for i in range(1, N_SW + 1):
        for _ in range(HOSTS_PER_SW):
            k += 1
            name, s = "h%d" % k, "s%d" % i
            port = len(sw[s]["ports"]) + 1
            sw[s]["ports"][str(port)] = name
            ip, mac = C.host_address(k)
            hosts[name] = {"ip": ip, "mac": mac, "switch": s, "port": port}
    return {"format": "dtcg-inventory-1", "topology": "test_line", "controller": "c0", "switches": sw,
            "hosts": hosts, "links": links, "tcam_capacity": 20000, "protected": []}


@pytest.fixture()
def ryu_app(tmp_path, monkeypatch):
    inv = tmp_path / "inv.json"
    inv.write_text(json.dumps(inventory()))
    monkeypatch.setenv("DTCG_INVENTORY", str(inv))
    monkeypatch.setenv("DTCG_QDISC", "0")
    monkeypatch.setenv("DTCG_DELAY_PROBE_S", "0")
    monkeypatch.setenv("DTCG_FLOW_CHECK_EVERY", "7")
    import dtcg_ryu as R
    monkeypatch.setattr(R.hub, "spawn", lambda *a, **k: None)
    monkeypatch.setattr(R.hub, "spawn_after", lambda *a, **k: None)
    yield R
    R.use_flow_cache(False)


class FakeDP(object):
    def __init__(self, dpid, ofp, parser):
        self.id, self.ofproto, self.ofproto_parser, self.xid, self.sent = dpid, ofp, parser, 0, []

    def set_xid(self, msg):
        self.xid = (self.xid + 1) & self.ofproto.MAX_XID
        msg.set_xid(self.xid)

    def send_msg(self, msg):
        self.sent.append(msg)

    def send(self, buf):
        self.sent.append(buf)


class FakeSock(object):
    def __init__(self):
        self.datagrams = []

    def sendto(self, d, addr):
        self.datagrams.append(d)


class Table(object):
    """Flow table of a switch that evolves from poll to poll."""

    def __init__(self, dpid, ips, ports, rng, n):
        self.dpid, self.ips, self.ports, self.rng, self.rules, self.counter, self.now = dpid, ips, ports, rng, {}, 0, 50.0
        empty = struct.pack("!HH", 1, 4) + b"\0" * 4
        lldp = struct.pack("!HH", 1, 10) + struct.pack("!HBB", 0x8000, 5 << 1, 2) + b"\x88\xcc" + b"\0" * 6
        self.fixed = [(lldp, F.apply_output(0xFFFFFFFD), 0, 0xFFFF, 0),                 # LLDP trap, cookie 0
                      (empty, F.apply_output(0xFFFFFFFD), 1, 0, C.make_cookie(C.KIND_BASELINE, 1)),
                      (empty, struct.pack("!HHB3x", 1, 8, 1), 0, 0, C.make_cookie(C.KIND_BASELINE, 2))]
        for _ in range(n):
            self.add()

    def add(self):
        r = self.rng
        self.counter += 1
        proto = r.choice([6, 17, 1, 6])
        src, dst = r.sample(self.ips, 2)
        sp, dport = (r.randint(1024, 65000), r.choice([80, 443, 5201])) if proto != 1 else (None, None)
        cookie = C.reactive_cookie(self.counter + 10000 * self.dpid, ingress=r.random() < 0.3)
        self.rules[cookie] = [F.ipv4_match(r.choice(self.ports), src, dst, proto, sp, dport),
                              F.apply_output(r.choice(self.ports)), r.randint(1, 50), r.randint(60, 9000), self.now]

    def step(self, now):
        self.now = now
        for c in list(self.rules):
            if self.rng.random() < 0.05:
                del self.rules[c]
                self.add()
        for v in self.rules.values():
            v[2] += self.rng.randint(0, 9)
            v[3] += self.rng.randint(0, 900)

    def entries(self):
        out = []
        rows = [(m, i, t, p, c, 5, 500, self.now - 40.0) for m, i, t, p, c in self.fixed]
        rows += [(m, i, 1, 10, c, pk, nb, t0) for c, (m, i, pk, nb, t0) in self.rules.items()]
        for m, i, table, prio, cookie, pk, nb, t0 in rows:
            d = self.now - t0
            body = m + i
            out.append(struct.pack("!HBxIIHHHH4xQQQ", 48 + len(body), table, int(d), int((d % 1) * 1e9), prio,
                                   10 if table == 1 and prio == 10 else 0, 0, 0, cookie, pk, nb) + body)
        return out


def multipart(xid, mp_type, entries, limit=4000):
    """Replies as OVS sends them: split into several messages (OFPMPF_REPLY_MORE)."""
    chunks, cur, size = [], [], 16
    for e in entries:
        if cur and size + len(e) > limit:
            chunks.append(cur)
            cur, size = [], 16
        cur.append(e)
        size += len(e)
    chunks.append(cur)
    return [struct.pack("!BBHI", 4, 19, 16 + sum(map(len, ch)), xid) + struct.pack("!HH4x", mp_type, int(i < len(chunks) - 1))
            + b"".join(ch) for i, ch in enumerate(chunks)]


def snapshot_text(datagrams):
    """JSON of a snapshot from its chunk datagrams (zlib-compressed or not)."""
    payload = b"".join(x[len(C.WIRE_MAGIC) + 8:] for x in datagrams)
    return (payload if datagrams[0][:4] == C.WIRE_MAGIC_RAW else zlib.decompress(payload)).decode()


def run(R, cache, ticks=40, n_rules=120, binary=False, extra=()):
    from ryu.controller import ofp_event
    from ryu.ofproto import ofproto_parser, ofproto_v1_3, ofproto_v1_3_parser

    class Wsgi(object):
        def register(self, *a, **k):
            pass

    if binary:
        R.use_flow_wire_binary()
    else:
        R.use_flow_cache(cache)
    app = R.DtcgRyu(wsgi=Wsgi())
    app.proc, app.sock = None, FakeSock()
    app.dps = {d: FakeDP(d, ofproto_v1_3, ofproto_v1_3_parser) for d in app.sw_name}
    rng = random.Random(11)
    ips = sorted(h["ip"] for h in app.hosts.values())
    tables = {d: Table(d, ips, sorted(int(p) for p in app.inv["switches"][app.sw_name[d]]["ports"]), rng, n_rules)
              for d in sorted(app.dps)}
    for t in tables.values():                         # rules only Ryu's own parser decodes, and others
        t.fixed += list(extra)
    for d, t in tables.items():                       # rules of the app waiting for their first stats reply
        for c in list(t.rules)[:2] + [t.fixed[1][4]]:
            app.pending_cookies[c] = app.sw_name[d]
    events = {"flow": ofp_event.EventOFPFlowStatsReply, "port": ofp_event.EventOFPPortStatsReply,
              "table": ofp_event.EventOFPTableStatsReply}
    texts = []
    for k in range(500, 500 + ticks):
        for t in tables.values():
            t.step(k * 0.1)
        for dp in app.dps.values():
            dp.sent = []
        app._start_round(k, k * 0.1)
        n0 = len(app.sock.datagrams)
        for d, dp in sorted(app.dps.items()):
            for req in dp.sent:
                key = app.xid_round.get((d, getattr(req, "xid", None)))
                if key is None:
                    continue
                kind = key[1]
                if kind == "flow":
                    ents, mp = tables[d].entries(), 1
                elif kind == "table":
                    ents, mp = [struct.pack("!B3xIQQ", i, len(tables[d].rules) if i == 1 else 2 * (i == 0), i, i)
                                for i in range(254)], 3
                else:
                    ports = sorted(int(p) for p in app.inv["switches"][app.sw_name[d]]["ports"])
                    ents, mp = [struct.pack("!I4xQQQQQQQQQQQQII", p, k * p, k, 99 * k, 98 * k, 0, 0, 0, 0, 0, 0, 0, 0,
                                            5, 0) for p in ports + [0xFFFFFFFE]], 4
                for buf in multipart(req.xid, mp, ents):
                    msg = ofproto_parser.msg(dp, 4, 19, len(buf), req.xid, bytearray(buf))
                    getattr(app, kind + "_stats_reply")(events[kind](msg))
        r = app.rounds.get(k)
        if r is not None and not r.done:
            app._finish_round(k)
        dg = app.sock.datagrams[n0:]
        text = snapshot_text(dg)
        text = re.sub(r'"collected_at":[0-9.eE+-]+', '"collected_at":0', text)
        texts.append(re.sub(r'"flows_reply_ms":[0-9.eE+-]+', '"flows_reply_ms":0', text))
    return texts, app


def test_flow_cache_leaves_the_snapshots_unchanged(ryu_app):
    R = ryu_app
    plain, app0 = run(R, False)
    fast, app1 = run(R, True)
    assert len(plain) == len(fast) == 40
    for i, (a, b) in enumerate(zip(plain, fast)):
        assert a == b, "snapshot %d differs" % i
    snaps = [json.loads(t) for t in plain]
    assert sum(1 for s in snaps for sw in s["switches"] if "flows" in sw) >= 30      # flow tables were in them
    assert app0.approved_signatures() == app1.approved_signatures() and app1.approved_signatures()
    st = app1.flow_cache_state()
    assert st["on"] and st["mismatches"] == 0 and st["hits"] > st["misses"]
    assert st["snapshots_checked"] > 0 and st["replies_checked"] > 0
    assert app0.flow_cache_state() == {"on": False}


def test_flow_cache_switches_itself_off_at_a_difference(ryu_app):
    R = ryu_app
    R.use_flow_cache(True)
    plain, _ = run(R, False, ticks=12)

    # a broken fragment: the cache must notice it at its next check and send the plain rows
    orig = R.DtcgRyu._flows_text

    def broken(self, dp, name, stats):
        return orig(self, dp, name, stats).replace('"in_port":', '"in_port" :', 1)

    R.DtcgRyu._flows_text = broken
    try:
        fast, app = run(R, True, ticks=12)
    finally:
        R.DtcgRyu._flows_text = orig
    st = app.flow_cache_state()
    assert st["mismatches"] >= 1 and not st["on"]
    k = next(i for i, t in enumerate(fast) if t == plain[i] and '"flows"' in t)   # the checked snapshot is right
    assert all(a == b for a, b in zip(plain[k:], fast[k:]))                       # and so is everything after it


def square_inventory(paths=True):
    """Two cores s1, s2 and two edge switches s3, s4, each linked to both cores, one host per edge
    switch. The model routes s3 -> s4 over s2 and s4 -> s3 over s1; the first switch in name order
    would be s1 both ways."""
    sw = {s: {"dpid": int(s[1:]), "ports": {}} for s in ("s1", "s2", "s3", "s4")}
    links = []
    for a, b in (("s1", "s2"), ("s3", "s1"), ("s3", "s2"), ("s4", "s2"), ("s4", "s1")):
        pa, pb = len(sw[a]["ports"]) + 1, len(sw[b]["ports"]) + 1
        sw[a]["ports"][str(pa)] = b
        sw[b]["ports"][str(pb)] = a
        links.append({"src": a, "src_port": pa, "dst": b, "dst_port": pb})
    hosts = {}
    for k, s in ((1, "s3"), (2, "s4")):
        port = len(sw[s]["ports"]) + 1
        sw[s]["ports"][str(port)] = "h%d" % k
        ip, mac = C.host_address(k)
        hosts["h%d" % k] = {"ip": ip, "mac": mac, "switch": s, "port": port}
    inv = {"format": "dtcg-inventory-1", "topology": "test_square", "controller": "c0", "switches": sw,
           "hosts": hosts, "links": links, "tcam_capacity": 20000, "protected": []}
    if paths:
        inv["paths"] = {"s3": {"s4": ["s3", "s2", "s4"], "s1": ["s3", "s1"], "s2": ["s3", "s2"]},
                        "s4": {"s3": ["s4", "s1", "s3"], "s1": ["s4", "s1"], "s2": ["s4", "s2"]}}
    return inv


def square_app(R, tmp_path, monkeypatch, paths=True, model_paths=None):
    from ryu.ofproto import ofproto_v1_3, ofproto_v1_3_parser

    class Wsgi(object):
        def register(self, *a, **k):
            pass

    inv = tmp_path / "square.json"
    inv.write_text(json.dumps(square_inventory(paths)))
    monkeypatch.setenv("DTCG_INVENTORY", str(inv))
    if model_paths is not None:
        monkeypatch.setenv("DTCG_MODEL_PATHS", model_paths)
    app = R.DtcgRyu(wsgi=Wsgi())
    app.proc, app.sock = None, FakeSock()
    app.dps = {d: FakeDP(d, ofproto_v1_3, ofproto_v1_3_parser) for d in app.sw_name}
    return app


def test_routing_follows_the_model_paths(ryu_app, tmp_path, monkeypatch):
    app = square_app(ryu_app, tmp_path, monkeypatch)
    assert app._switch_path("s3", "s4") == ["s3", "s2", "s4"]
    assert app._switch_path("s4", "s3") == ["s4", "s1", "s3"]
    # a flow h1 -> h2 enters at s3: rules at s4, s2 and s3, none at the other core
    h1, h2 = app.hosts["h1"], app.hosts["h2"]
    app._ipv4_in(app.dps[3], h1["port"], (h1["ip"], h2["ip"], 6, 40000, 80), b"\0" * 64)
    assert app.dps[2].sent and app.dps[4].sent and app.dps[3].sent and not app.dps[1].sent


def test_routing_falls_back_to_the_shortest_path(ryu_app, tmp_path, monkeypatch):
    app = square_app(ryu_app, tmp_path, monkeypatch)
    # the model's link s2 - s4 is down: shortest path in the current graph
    app.inv_links = {l for l in app.inv_links if {l[0], l[2]} != {"s2", "s4"}}
    assert app._switch_path("s3", "s4") == ["s3", "s1", "s4"]
    # switched off, or an inventory without paths: the first switch in name order, as before
    assert square_app(ryu_app, tmp_path, monkeypatch, model_paths="0")._switch_path("s3", "s4") == ["s3", "s1", "s4"]
    assert square_app(ryu_app, tmp_path, monkeypatch, paths=False)._switch_path("s3", "s4") == ["s3", "s1", "s4"]


# ------------------------------------------------------------------ binary flow tables (DTCG_FLOW_WIRE)
def _oxm(field, payload, mask=b""):
    return struct.pack("!HBB", 0x8000, (field << 1) | (1 if mask else 0), len(payload) + len(mask)) + payload + mask


def _match(*tlvs):
    body = b"".join(tlvs)
    n = 4 + len(body)
    return struct.pack("!HH", 1, n) + body + b"\0" * ((n + 7) // 8 * 8 - n)


def _actions(*acts, itype=4):
    body = b"".join(acts)
    return struct.pack("!HH4x", itype, 8 + len(body)) + body


def _set_field(tlv):
    n = 4 + len(tlv)
    return struct.pack("!HH", 25, (n + 7) // 8 * 8) + tlv + b"\0" * ((n + 7) // 8 * 8 - n)


_IP = socket.inet_aton
_TCP_HDR = (_oxm(5, b"\x08\x00"), _oxm(10, b"\x06"))
EXTRA = [   # (match, instructions, table, priority, cookie): what the attacks and the policy install
    (_match(*_TCP_HDR, _oxm(11, _IP("10.0.0.1")), _oxm(12, _IP("10.0.0.2")), _oxm(14, struct.pack("!H", 3306))),
     _actions(_set_field(_oxm(14, struct.pack("!H", 22))), F.output_action(2)), 0, 30005, 0),       # rewrite
    (_match(*_TCP_HDR, _oxm(12, _IP("10.0.0.3")), _oxm(14, struct.pack("!H", 22))),
     _actions(_set_field(_oxm(3, bytes.fromhex("0200000000aa"))), _set_field(_oxm(12, _IP("10.0.0.9"))),
              F.output_action(1)), 0, 30006, 0),                                                     # hijack
    (_match(_oxm(5, b"\x08\x00"), _oxm(12, _IP("10.0.0.0"), _IP("255.255.255.0"))),
     F.apply_output(1) + struct.pack("!HHB3x", 1, 8, 1), 0, 30007, 0),                              # mirror
    (_match(_oxm(6, struct.pack("!H", 0x1005))), _actions(F.output_action(1)), 0, 40, 0),          # vlan_vid
    (_match(_oxm(5, b"\x86\xdd"), _oxm(27, socket.inet_pton(socket.AF_INET6, "2001:db8::7"))), b"", 0, 41, 0),
    (_match(*_TCP_HDR), _actions(struct.pack("!HHI", 22, 8, 7)) + struct.pack("!HH4x", 5, 8), 0, 42, 0),
    (_match(*_TCP_HDR), struct.pack("!HHI", 6, 8, 3) + _actions(struct.pack("!HH4x", 24, 8), F.output_action(4),
                                                              itype=3), 0, 43, C.policy_cookie(1, 0)),
]


def _ofbin():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "ofbin", os.path.join(HERE, "..", "src", "dt_catgard", "collector", "ofbin.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_binary_flow_tables_give_the_rows_of_the_json_encoding(ryu_app):
    R = ryu_app
    ofbin = _ofbin()
    plain, app0 = run(R, False, ticks=25, extra=EXTRA)
    binary, app1 = run(R, False, ticks=25, extra=EXTRA, binary=True)
    assert len(plain) == len(binary) == 25
    caches, n_rows, n_tables = {}, 0, 0
    for a, b in zip(plain, binary):
        sa, sb = json.loads(a), json.loads(b)
        assert sa.pop("format") == C.SNAPSHOT_FORMAT and sb.pop("format") == C.SNAPSHOT_FORMAT_BIN
        for wa, wb in zip(sa["switches"], sb["switches"]):
            assert ("flows" in wa) == ("flows_of" in wb) and "flows" not in wb
            if "flows" in wa:
                rows, caches[wb["name"]] = ofbin.decode_rows(ofbin.b64decode(wb.pop("flows_of")),
                                                             caches.get(wb["name"]))
                assert json.loads(json.dumps(rows)) == wa.pop("flows")
                assert ofbin.count_entries(ofbin.b64decode(json.loads(b)["switches"][sb["switches"].index(wb)]
                                                           ["flows_of"])) == len(rows)
                n_rows += len(rows)
                n_tables += 1
        assert sa == sb                               # everything else is the same
    assert n_tables >= 20 and n_rows > 20 * 120
    # the same notes of approved rules (pending cookies, LLDP trap) and the same state counts
    assert app0.approved_signatures() == app1.approved_signatures() and app1.approved_signatures()
    assert app0.state()["switches"] == app1.state()["switches"]
    assert not app1.pending_cookies or set(app1.pending_cookies) == set(app0.pending_cookies)
    assert len(app0._flow_entries(1)) == len(app1._flow_entries(1)) and app1.lldp_seen
    st0 = sorted((e.cookie, e.priority, e.table_id) for e in app0._flow_entries(1))
    assert st0 == sorted((e.cookie, e.priority, e.table_id) for e in app1._flow_entries(1))


def test_ofbin_action_names_are_ryus(ryu_app):
    """Every OpenFlow 1.3 action type Ryu knows has the name actions_of gives it."""
    from ryu.ofproto import ofproto_v1_3_parser as P
    ofbin = _ofbin()
    for atype, cls in P.OFPAction._ACTION_TYPES.items():
        if atype == 0:
            continue
        name = cls.__name__.replace("OFPAction", "").lower()
        assert ofbin.ACTION_NAMES.get(atype) == name, (atype, cls.__name__)


# ------------------------------------------------------------------ policy meters
def test_policy_meters_carry_the_burst_of_the_twin(ryu_app, tmp_path, monkeypatch):
    """A meter rule of a policy: OFPMeterMod with PKTPS and BURST, burst_size = rate * METER_BURST_S packets
    (at least one), the depth the twin's evaluator gives a meter."""
    from ryu.ofproto import ofproto_v1_3 as ofp
    from ryu.ofproto.ofproto_v1_3_parser import OFPMeterMod
    app = square_app(ryu_app, tmp_path, monkeypatch)
    rule = {"switch": "s3", "match": {"in_port": "h1"}, "action": "meter", "priority": 5, "rate_limit_pps": 100.0,
            "hard_timeout": 10.0, "idle_timeout": 0.0, "cookie": 1}
    assert app._install_rules(1, [rule]) == (1, 0)
    mods = [m for m in app.dps[3].sent if isinstance(m, OFPMeterMod)]
    assert len(mods) == 1 and mods[0].flags == ofp.OFPMF_PKTPS | ofp.OFPMF_BURST
    band = mods[0].bands[0]
    assert band.rate == 100 and band.burst_size == int(round(100 * ryu_app.METER_BURST_S)) == 5
    app._install_rules(2, [dict(rule, rate_limit_pps=3.0)])
    low = [m for m in app.dps[3].sent if isinstance(m, OFPMeterMod)][-1]
    assert low.bands[0].rate == 3 and low.bands[0].burst_size == 1
