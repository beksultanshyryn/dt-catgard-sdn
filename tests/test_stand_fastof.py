"""Fast OpenFlow parsers of the testbed controller (stand/ryu_app/dtcg_fastof.py).

The entries are built byte by byte (OpenFlow 1.3 layout); when Ryu is importable (the
Ryu venv) the same bytes are also parsed by Ryu and the results compared.
"""
import os
import socket
import struct
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "stand", "ryu_app"))
import dtcg_fastof as F  # noqa: E402

OFPP_CONTROLLER = 0xFFFFFFFD


def oxm(field, payload, mask=None):
    body = payload + (mask or b"")
    return struct.pack("!HBB", 0x8000, (field << 1) | (1 if mask else 0), len(body)) + body


def match_bytes(fields):
    tlvs = b"".join(fields)
    length = 4 + len(tlvs)
    pad = (length + 7) // 8 * 8 - length
    return struct.pack("!HH", 1, length) + tlvs + b"\0" * pad


def ip(a):
    return socket.inet_aton(a)


def output(port, max_len=0xFFE5):
    return struct.pack("!HHIH6x", 0, 16, port, max_len)


def apply_actions(*acts, itype=4):
    body = b"".join(acts)
    return struct.pack("!HH4x", itype, 8 + len(body)) + body


def goto(table):
    return struct.pack("!HHB3x", 1, 8, table)


def meter(mid):
    return struct.pack("!HHI", 6, 8, mid)


def flow_stats(match, insts, table=1, prio=10, cookie=7, pkts=11, nbytes=1234, dsec=3, dnsec=500, idle=10):
    body = match + b"".join(insts)
    length = 48 + len(body)
    hdr = struct.pack("!HBxIIHHHH4xQQQ", length, table, dsec, dnsec, prio, idle, 0, 0, cookie, pkts, nbytes)
    return hdr + body


TCP_MATCH = match_bytes([oxm(0, struct.pack("!I", 1)), oxm(5, struct.pack("!H", 0x0800)),
                         oxm(11, ip("10.0.0.1")), oxm(12, ip("10.0.0.6")), oxm(10, b"\x06"),
                         oxm(13, struct.pack("!H", 40000)), oxm(14, struct.pack("!H", 80))])
MASKED_MATCH = match_bytes([oxm(5, struct.pack("!H", 0x0800)),
                            oxm(12, ip("10.0.0.0"), ip("255.255.255.0")),
                            oxm(3, bytes.fromhex("0200000000aa"), bytes.fromhex("ffffffffff00"))])
EMPTY_MATCH = match_bytes([])

ENTRIES = [
    flow_stats(TCP_MATCH, [apply_actions(output(2))]),
    flow_stats(MASKED_MATCH, [goto(1)], table=0, prio=30000, cookie=0xD7C6010000000003),
    flow_stats(EMPTY_MATCH, [apply_actions(output(OFPP_CONTROLLER))], prio=0),
    flow_stats(EMPTY_MATCH, [], table=0, prio=2),
    flow_stats(TCP_MATCH, [meter(5), apply_actions(output(3), output(4))], prio=5),
    flow_stats(TCP_MATCH, [apply_actions(output(2), itype=3)], prio=6),
]
UNSUPPORTED = [
    flow_stats(match_bytes([oxm(6, struct.pack("!H", 0x1005))]), [apply_actions(output(1))]),     # vlan_vid
    flow_stats(TCP_MATCH, [struct.pack("!HH4x", 4, 16) + struct.pack("!HH4x", 17, 8)]),        # push_vlan
    flow_stats(match_bytes([struct.pack("!HBB", 0xFFFF, 0, 4) + b"\0" * 4]), []),              # experimenter
]


def test_flow_stats_fields_and_match():
    e = F.parse_flow_stats(ENTRIES[0], 0)
    assert e.length == len(ENTRIES[0])
    assert (e.table_id, e.priority, e.cookie, e.packet_count, e.byte_count) == (1, 10, 7, 11, 1234)
    assert (e.duration_sec, e.duration_nsec, e.idle_timeout, e.hard_timeout) == (3, 500, 10, 0)
    assert e.match == {"in_port": 1, "eth_type": 0x0800, "ipv4_src": "10.0.0.1", "ipv4_dst": "10.0.0.6",
                       "ip_proto": 6, "tcp_src": 40000, "tcp_dst": 80}
    assert len(e.instructions) == 1 and [a.port for a in e.instructions[0].actions] == [2]


def test_masked_goto_meter_controller_drop():
    e = F.parse_flow_stats(ENTRIES[1], 0)
    assert e.match == {"eth_type": 0x0800, "ipv4_dst": ("10.0.0.0", "255.255.255.0"),
                       "eth_dst": ("02:00:00:00:00:aa", "ff:ff:ff:ff:ff:00")}
    assert e.instructions[0].table_id == 1 and not hasattr(e.instructions[0], "actions")
    e = F.parse_flow_stats(ENTRIES[2], 0)
    assert e.match == {} and e.instructions[0].actions[0].port == OFPP_CONTROLLER
    e = F.parse_flow_stats(ENTRIES[3], 0)
    assert e.instructions == []
    e = F.parse_flow_stats(ENTRIES[4], 0)
    assert e.instructions[0].meter_id == 5 and [a.port for a in e.instructions[1].actions] == [3, 4]


def test_body_walk_and_unsupported_fallback():
    body = b"".join(ENTRIES)
    off, out = 0, []
    while off < len(body):
        e = F.parse_flow_stats(body, off)
        out.append(e)
        off += e.length
    assert len(out) == len(ENTRIES) and off == len(body)
    for raw in UNSUPPORTED:
        assert F.parse_flow_stats(raw, 0) is None
    assert F.parse_flow_stats(ENTRIES[0][:30], 0) is None        # truncated


def frame(proto, payload, frag=0, ihl=5):
    opts = b"\x01" * (4 * ihl - 20)
    iph = struct.pack("!BBHHHBBH4s4s", 0x40 | ihl, 0, 20 + len(opts) + len(payload), 1, frag, 64, proto, 0,
                      ip("10.0.0.1"), ip("10.0.0.6")) + opts
    return b"\x02" * 6 + b"\x04" * 6 + b"\x08\x00" + iph + payload


def test_ipv4_five_tuple():
    tcp = struct.pack("!HHIIBBHHH", 40000, 80, 1, 0, 0x50, 0x02, 1024, 0, 0)
    assert F.ipv4_five_tuple(frame(6, tcp)) == ("10.0.0.1", "10.0.0.6", 6, 40000, 80)
    assert F.ipv4_five_tuple(frame(6, tcp, ihl=6)) == ("10.0.0.1", "10.0.0.6", 6, 40000, 80)
    assert F.ipv4_five_tuple(bytearray(frame(17, struct.pack("!HHHH", 5353, 53, 8, 0)))) == \
        ("10.0.0.1", "10.0.0.6", 17, 5353, 53)
    assert F.ipv4_five_tuple(frame(1, b"\x08\x00\x00\x00\x00\x01\x00\x01")) == ("10.0.0.1", "10.0.0.6", 1, None, None)
    assert F.ipv4_five_tuple(frame(6, tcp, frag=100)) == ("10.0.0.1", "10.0.0.6", 6, None, None)
    arp = b"\xff" * 6 + b"\x04" * 6 + b"\x08\x06" + b"\0" * 28
    assert F.ipv4_five_tuple(arp) is None
    assert F.ipv4_five_tuple(frame(6, tcp)[:30]) is None


def test_same_result_as_ryu():
    parser = pytest.importorskip("ryu.ofproto.ofproto_v1_3_parser")
    for raw in ENTRIES:
        mine = F.parse_flow_stats(raw, 0)
        ref = parser.OFPFlowStats.parser(bytearray(raw), 0)
        for a in ("length", "table_id", "duration_sec", "duration_nsec", "priority", "idle_timeout",
                  "hard_timeout", "flags", "cookie", "packet_count", "byte_count"):
            assert getattr(mine, a) == getattr(ref, a), a
        assert dict(mine.match.items()) == dict(ref.match.items())
        assert len(mine.instructions) == len(ref.instructions)
        for mi, ri in zip(mine.instructions, ref.instructions):
            assert hasattr(mi, "actions") == hasattr(ri, "actions")
            if hasattr(ri, "actions"):
                assert [a.port for a in mi.actions] == [a.port for a in ri.actions]
            for a in ("table_id", "meter_id"):
                assert getattr(mi, a, None) == getattr(ri, a, None)


def test_builders_layout():
    m = F.ipv4_match(1, "10.0.0.1", "10.0.0.6", 6, 40000, 80)
    assert len(m) % 8 == 0
    parsed, plen = F.parse_match(m, 0)
    assert plen == len(m)
    assert parsed == {"in_port": 1, "eth_type": 0x0800, "ip_proto": 6, "ipv4_src": "10.0.0.1",
                      "ipv4_dst": "10.0.0.6", "tcp_src": 40000, "tcp_dst": 80}
    assert F.parse_match(F.ipv4_match(2, "10.0.0.1", "10.0.0.6", 17, 1, 2), 0)[0]["udp_dst"] == 2
    assert "tcp_src" not in F.parse_match(F.ipv4_match(2, "10.0.0.1", "10.0.0.6", 1), 0)[0]
    fm = F.flow_mod_add(77, 5, 1, 10, m, F.apply_output(3), idle_timeout=10)
    version, mtype, length, xid = struct.unpack_from("!BBHI", fm, 0)
    assert (version, mtype, length, xid) == (4, 14, len(fm), 77)
    po = F.packet_out(78, 1, 2, b"\x01" * 60)
    assert struct.unpack_from("!BBHI", po, 0) == (4, 13, len(po), 78) and po.endswith(b"\x01" * 60)


def test_builders_same_bytes_as_ryu():
    parser = pytest.importorskip("ryu.ofproto.ofproto_v1_3_parser")
    ofp = pytest.importorskip("ryu.ofproto.ofproto_v1_3")

    class DP(object):
        ofproto = ofp
        ofproto_parser = parser

    cases = [(1, "10.0.0.1", "10.0.0.6", 6, 40000, 80), (3, "10.0.0.4", "10.0.0.2", 17, 5353, 53),
             (2, "10.0.0.5", "10.0.0.1", 1, None, None), (2, "10.0.0.5", "10.0.0.1", 6, None, None)]
    for in_port, src, dst, proto, sport, dport in cases:
        kw = dict(in_port=in_port, eth_type=0x0800, ipv4_src=src, ipv4_dst=dst, ip_proto=proto)
        if sport is not None:
            kw.update({"tcp_src": sport, "tcp_dst": dport} if proto == 6 else {"udp_src": sport, "udp_dst": dport})
        mod = parser.OFPFlowMod(datapath=DP, cookie=0xD7C6020000000003, cookie_mask=0, table_id=1,
                                command=ofp.OFPFC_ADD, idle_timeout=10, hard_timeout=0, priority=10,
                                buffer_id=ofp.OFP_NO_BUFFER, out_port=ofp.OFPP_ANY, out_group=ofp.OFPG_ANY,
                                flags=0, match=parser.OFPMatch(**kw),
                                instructions=[parser.OFPInstructionActions(ofp.OFPIT_APPLY_ACTIONS,
                                                                           [parser.OFPActionOutput(4)])])
        mod.set_xid(12345)
        mod.serialize()
        mine = F.flow_mod_add(12345, 0xD7C6020000000003, 1, 10, F.ipv4_match(in_port, src, dst, proto, sport, dport),
                              F.apply_output(4), idle_timeout=10)
        assert bytes(mod.buf) == mine, (proto, sport)
    po = parser.OFPPacketOut(datapath=DP, buffer_id=ofp.OFP_NO_BUFFER, in_port=ofp.OFPP_CONTROLLER,
                             actions=[parser.OFPActionOutput(2)], data=b"\x02" * 64)
    po.set_xid(9)
    po.serialize()
    assert bytes(po.buf) == F.packet_out(9, ofp.OFPP_CONTROLLER, 2, b"\x02" * 64)


if __name__ == "__main__":       # e.g. /opt/ryu-venv/bin/python tests/test_stand_fastof.py
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)


# ------------------------------------------------- cache of decoded rules (DTCG_FLOW_CACHE)
ATTRS = ("length", "table_id", "duration_sec", "duration_nsec", "priority", "idle_timeout", "hard_timeout",
         "flags", "cookie", "packet_count", "byte_count", "match")


def later_poll(raw, pkts, nbytes, dsec, dnsec):
    """The same rule at a later poll: only the duration and the counters differ."""
    length, table = struct.unpack_from("!HB", raw, 0)
    prio, idle, hard, flags = struct.unpack_from("!HHHH", raw, 12)
    cookie = struct.unpack_from("!Q", raw, 24)[0]
    return struct.pack("!HBxIIHHHH4xQQQ", length, table, dsec, dnsec, prio, idle, hard, flags, cookie,
                       pkts, nbytes) + raw[48:]


def inst_key(insts):
    return [(type(i).__name__, getattr(i, "table_id", None), getattr(i, "meter_id", None),
             [(a.port, a.max_len) for a in getattr(i, "actions", [])]) for i in insts]


def test_cached_parse_gives_the_same_entries_and_decodes_a_rule_once():
    cache = F.TemplateCache()
    firsts = [F.parse_flow_stats(raw, 0, cache) for raw in ENTRIES]
    assert cache.misses == len(ENTRIES) and cache.hits == 0
    for raw, first in zip(ENTRIES, firsts):
        ref0 = F.parse_flow_stats(raw, 0)
        assert all(getattr(first, a) == getattr(ref0, a) for a in ATTRS)
        later = later_poll(raw, 99, 5555, 7, 123)
        e = F.parse_flow_stats(bytearray(later), 0, cache)          # Ryu hands over a bytearray
        ref = F.parse_flow_stats(later, 0)
        for a in ATTRS:
            assert getattr(e, a) == getattr(ref, a), a
        assert inst_key(e.instructions) == inst_key(ref.instructions)
        assert (e.packet_count, e.byte_count, e.duration_sec, e.duration_nsec) == (99, 5555, 7, 123)
        assert e.tpl is first.tpl and e.match is first.match and ref.tpl is None
    assert cache.hits == len(ENTRIES) and len(cache) == len(ENTRIES)


def test_cached_parse_tells_rules_apart_by_every_static_field():
    cache = F.TemplateCache()
    raw = ENTRIES[0]
    base = F.parse_flow_stats(raw, 0, cache).tpl
    variants = [
        raw[:24] + struct.pack("!Q", 8) + raw[32:],                    # cookie
        raw[:12] + struct.pack("!H", 11) + raw[14:],                   # priority
        raw[:14] + struct.pack("!H", 5) + raw[16:],                    # idle timeout
        raw[:16] + struct.pack("!H", 30) + raw[18:],                   # hard timeout
        raw[:18] + struct.pack("!H", 1) + raw[20:],                    # flags
        raw[:2] + b"\x00" + raw[3:],                                   # table
        raw[:-16] + output(3),                                         # output port
        flow_stats(match_bytes([oxm(0, struct.pack("!I", 2))] + [oxm(f, p) for f, p in (
            (5, struct.pack("!H", 0x0800)), (11, ip("10.0.0.1")), (12, ip("10.0.0.6")), (10, b"\x06"),
            (13, struct.pack("!H", 40000)), (14, struct.pack("!H", 80)))]), [apply_actions(output(2))]),  # in_port
    ]
    for v in variants:
        e = F.parse_flow_stats(v, 0, cache)
        ref = F.parse_flow_stats(v, 0)
        assert e.tpl is not base
        assert all(getattr(e, a) == getattr(ref, a) for a in ATTRS)
        assert inst_key(e.instructions) == inst_key(ref.instructions)
    for raw in UNSUPPORTED:
        assert F.parse_flow_stats(raw, 0, cache) is None              # Ryu's parser, not cached
    assert F.parse_flow_stats(ENTRIES[0][:60], 0, cache) is None       # truncated
    assert len(cache) == 1 + len(variants)


def test_template_cache_keeps_rules_that_are_seen_and_is_bounded():
    now = [0.0]
    c = F.TemplateCache(period_s=10.0, max_templates=8, clock=lambda: now[0])
    c.put("a", 1)
    c.put("b", 2)
    now[0] = 11.0
    c.put("c", 3)                          # a new generation; a and b are in the previous one
    assert c.get("a") == 1                 # seen again: kept
    now[0] = 22.0
    c.put("d", 4)                          # b was not seen for a whole generation: dropped
    assert c.get("b") is None and c.get("a") == 1 and c.get("c") == 3 and c.get("d") == 4
    for i in range(100):
        c.put(i, i)
    assert len(c) <= 8 and c.get(99) == 99
    s = c.stats()
    assert s["misses"] == 104 and s["templates"] == len(c)


def test_table_stats_summed_in_one_element():
    rows = [(0, 3), (1, 1500), (2, 0)] + [(t, 0) for t in range(3, 254)]
    body = b"".join(struct.pack("!B3xIQQ", t, a, 10 * t + a, t) for t, a in rows)
    tot = F.parse_table_stats_total(bytearray(body), 0)
    assert tot.length == len(body) and tot.tables == 254 and tot.active_count == 1503
    assert tot.lookup_count == sum(10 * t + a for t, a in rows) and tot.matched_count == sum(range(254))
    assert F.parse_table_stats_total(body[:-1], 0) is None and F.parse_table_stats_total(body, len(body)) is None
    hdr = struct.pack("!BBHI", 4, 19, 16 + len(body), 5) + struct.pack("!HH4x", 3, 0)
    assert F.parse_table_stats_total(hdr + body, 16).active_count == 1503
