"""OpenFlow 1.3 flow-stats entries -> compact flow rows, the same rows the Ryu app sends as JSON.

STANDALONE (standard library only, no package imports): the collector imports it (snapshot.py), and
the tests that run in the Ryu venv (tests/test_stand_ryu_app.py) load it by path to compare its rows
with the JSON rows of the Ryu app.

Why: with DTCG_FLOW_WIRE=binary (the default since 16.10.2026) the Ryu app no longer decodes every
rule of a flow-stats reply and encodes it as a JSON row (about 1.8 us per rule in Python 3.9, i.e.
25 ms for the 13 500 rules of a core switch of scaled_10x50, on the critical path of every snapshot
with that table); it forwards the entries as OVS sent them, base64-encoded in the switch's
"flows_of". The collector decodes them after the message of the tick is out (FeatureCollector,
deferred flow tables), so neither side spends the time before the twin's deadline.

``decode_rows(buf, prev)`` gives the rows of one table: [match, priority, cookie, packet_count,
byte_count, duration_sec, duration_nsec, idle_timeout, hard_timeout, table_id, actions, out_ports]
(snapshot.FlowStat order) with the Ryu app's field names and value forms (dtcg_ryu.DtcgRyu._flow_row:
match_dict, actions_of): match fields by OXM name, addresses as text, masked values as [value, mask];
actions "output:<port>" / "output:controller" / "output:in_port" / "output:flood" / "output:normal",
"goto:<table>", "meter:<id>", any other action by the lower-case name of Ryu's action class
("setfield", "group", ...). A rule keeps its static part (table, priority, timeouts, flags, cookie,
match, instructions) from poll to poll; ``prev`` (the cache returned for the previous table of the
same switch) gives those rules their decoded match and actions without decoding them again, so a
rule is decoded once (rows of the same rule share these objects; they are read-only).

ASSUMPTION (documented difference from Ryu): OXM fields outside the table below and experimenter
OXM classes appear as "oxm_<class>_<field>" with the payload as hex text, and experimenter actions
as "experimenter" (Ryu would name the Nicira / ONF class); the testbed's rules (reactive forwarding,
the app's ACLs and policies, the attacks' ovs-ofctl rules) use none of them.
"""
import base64
import socket
import struct

_FS_HDR = struct.Struct("!HBxIIHHHH4xQQQ")   # ofp_flow_stats without match (48 bytes)
_FS_HDR_SIZE = _FS_HDR.size
_U16 = struct.Struct("!H")
_U32 = struct.Struct("!I")
_U64 = struct.Struct("!Q")
_MATCH_HDR = struct.Struct("!HH")
_OXM_HDR = struct.Struct("!HBB")
_INST_HDR = struct.Struct("!HH")
_ACT_HDR = struct.Struct("!HH")

OFPXMC_OPENFLOW_BASIC = 0x8000
OFPIT_GOTO_TABLE = 1
OFPIT_WRITE_METADATA = 2
OFPIT_WRITE_ACTIONS = 3
OFPIT_APPLY_ACTIONS = 4
OFPIT_CLEAR_ACTIONS = 5
OFPIT_METER = 6
OFPAT_OUTPUT = 0

OFPP_IN_PORT = 0xFFFFFFF8
OFPP_NORMAL = 0xFFFFFFFA
OFPP_FLOOD = 0xFFFFFFFB
OFPP_ALL = 0xFFFFFFFC
OFPP_CONTROLLER = 0xFFFFFFFD
_SPECIAL_PORTS = {OFPP_CONTROLLER: "output:controller", OFPP_IN_PORT: "output:in_port",
                  OFPP_FLOOD: "output:flood", OFPP_ALL: "output:flood", OFPP_NORMAL: "output:normal"}

# action type -> lower-case Ryu class name without "OFPAction" (dtcg_ryu.actions_of)
ACTION_NAMES = {11: "copyttlout", 12: "copyttlin", 15: "setmplsttl", 16: "decmplsttl", 17: "pushvlan",
                18: "popvlan", 19: "pushmpls", 20: "popmpls", 21: "setqueue", 22: "group", 23: "setnwttl",
                24: "decnwttl", 25: "setfield", 26: "pushpbb", 27: "poppbb", 0xFFFF: "experimenter"}


def _mac(b):
    return ":".join("%02x" % x for x in b)


def _ip4(b):
    return socket.inet_ntoa(b)


def _ip6(b):
    return socket.inet_ntop(socket.AF_INET6, b)


def _uint(b):
    return int.from_bytes(b, "big")


# OXM basic field -> (Ryu name, payload size, decoder); Ryu's value forms
OXM_FIELDS = {
    0: ("in_port", 4, _uint), 1: ("in_phy_port", 4, _uint), 2: ("metadata", 8, _uint),
    3: ("eth_dst", 6, _mac), 4: ("eth_src", 6, _mac), 5: ("eth_type", 2, _uint),
    6: ("vlan_vid", 2, _uint), 7: ("vlan_pcp", 1, _uint), 8: ("ip_dscp", 1, _uint), 9: ("ip_ecn", 1, _uint),
    10: ("ip_proto", 1, _uint), 11: ("ipv4_src", 4, _ip4), 12: ("ipv4_dst", 4, _ip4),
    13: ("tcp_src", 2, _uint), 14: ("tcp_dst", 2, _uint), 15: ("udp_src", 2, _uint), 16: ("udp_dst", 2, _uint),
    17: ("sctp_src", 2, _uint), 18: ("sctp_dst", 2, _uint), 19: ("icmpv4_type", 1, _uint),
    20: ("icmpv4_code", 1, _uint), 21: ("arp_op", 2, _uint), 22: ("arp_spa", 4, _ip4), 23: ("arp_tpa", 4, _ip4),
    24: ("arp_sha", 6, _mac), 25: ("arp_tha", 6, _mac), 26: ("ipv6_src", 16, _ip6), 27: ("ipv6_dst", 16, _ip6),
    28: ("ipv6_flabel", 4, _uint), 29: ("icmpv6_type", 1, _uint), 30: ("icmpv6_code", 1, _uint),
    31: ("ipv6_nd_target", 16, _ip6), 32: ("ipv6_nd_sll", 6, _mac), 33: ("ipv6_nd_tll", 6, _mac),
    34: ("mpls_label", 4, _uint), 35: ("mpls_tc", 1, _uint), 36: ("mpls_bos", 1, _uint),
    37: ("pbb_isid", 3, _uint), 38: ("tunnel_id", 8, _uint), 39: ("ipv6_exthdr", 2, _uint),
}


def decode_match(buf, offset):
    """(match dict, padded length) of the ofp_match at offset."""
    _mtype, mlen = _MATCH_HDR.unpack_from(buf, offset)
    end = offset + mlen
    pos = offset + 4
    out = {}
    while pos + 4 <= end:
        cls, fh, plen = _OXM_HDR.unpack_from(buf, pos)
        pos += 4
        payload = bytes(buf[pos:pos + plen])
        pos += plen
        hasmask = fh & 1
        spec = OXM_FIELDS.get(fh >> 1) if cls == OFPXMC_OPENFLOW_BASIC else None
        if spec is not None and plen == spec[1] * (2 if hasmask else 1):
            name, size, dec = spec
            out[name] = [dec(payload[:size]), dec(payload[size:])] if hasmask else dec(payload)
        else:
            name = "oxm_%04x_%d" % (cls, fh >> 1)
            half = plen // 2
            out[name] = [payload[:half].hex(), payload[half:].hex()] if hasmask else payload.hex()
    return out, (mlen + 7) // 8 * 8


def decode_instructions(buf, offset, end):
    """(action strings, numeric output ports) of the instructions in buf[offset:end], as
    dtcg_ryu.actions_of renders them."""
    acts, ports = [], []
    pos = offset
    while pos + 4 <= end:
        itype, ilen = _INST_HDR.unpack_from(buf, pos)
        if ilen < 4:
            break
        if itype in (OFPIT_APPLY_ACTIONS, OFPIT_WRITE_ACTIONS, OFPIT_CLEAR_ACTIONS):
            apos, aend = pos + 8, pos + ilen
            while apos + 4 <= aend:
                atype, alen = _ACT_HDR.unpack_from(buf, apos)
                if alen < 4:
                    break
                if atype == OFPAT_OUTPUT:
                    port = _U32.unpack_from(buf, apos + 4)[0]
                    s = _SPECIAL_PORTS.get(port)
                    if s is None:
                        acts.append("output:%d" % port)
                        ports.append(port)
                    else:
                        acts.append(s)
                else:
                    acts.append(ACTION_NAMES.get(atype, "action%d" % atype))
                apos += alen
        elif itype == OFPIT_GOTO_TABLE:
            acts.append("goto:%d" % buf[pos + 4])
        elif itype == OFPIT_METER:
            acts.append("meter:%d" % _U32.unpack_from(buf, pos + 4)[0])
        pos += ilen
    return acts, ports


def _static(buf, off, length):
    match, mlen = decode_match(buf, off + _FS_HDR_SIZE)
    acts, ports = decode_instructions(buf, off + _FS_HDR_SIZE + mlen, off + length)
    return match, acts, ports


def decode_rows(buf, prev=None):
    """(rows, cache) of the flow-stats entries in buf (the bodies of a switch's multipart replies,
    concatenated). ``prev``: the cache of the previous table of the same switch (None at the first);
    the returned cache holds exactly the rules of this table."""
    rows = []
    cache = {}
    get = prev.get if prev else None
    unpack = _FS_HDR.unpack_from
    append = rows.append
    off, n = 0, len(buf)
    while off + _FS_HDR_SIZE <= n:
        (length, table_id, dsec, dnsec, prio, idle, hard, _flags, cookie, pkts,
         nbytes) = unpack(buf, off)
        if length < _FS_HDR_SIZE or off + length > n:
            raise ValueError("truncated flow-stats entry at offset %d" % off)
        # static bytes: table id, priority, timeouts, flags, cookie, match and instructions
        key = buf[off + 2:off + 4] + buf[off + 12:off + 32] + buf[off + _FS_HDR_SIZE:off + length]
        st = get(key) if get is not None else None
        if st is None:
            st = _static(buf, off, length)
        cache[key] = st
        append([st[0], prio, cookie, pkts, nbytes, dsec, dnsec, idle, hard, table_id, st[1], st[2]])
        off += length
    if off != n:
        raise ValueError("%d trailing bytes after the flow-stats entries" % (n - off))
    return rows, cache


def count_entries(buf):
    """Number of flow-stats entries in buf (walks the lengths, decodes nothing)."""
    off, n, k = 0, len(buf), 0
    unpack = _U16.unpack_from
    while off + _FS_HDR_SIZE <= n:
        length = unpack(buf, off)[0]
        if length < _FS_HDR_SIZE:
            break
        off += length
        k += 1
    return k


def b64decode(text):
    return base64.b64decode(text)


def b64encode(data):
    return base64.b64encode(data).decode("ascii")
