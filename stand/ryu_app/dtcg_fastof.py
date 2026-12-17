"""Fast parsing of the two OpenFlow 1.3 inputs the testbed controller handles in bulk.

STANDALONE (standard library only), like dtcg_common.py: used by dtcg_ryu.py under
ryu-manager and tested by tests/test_stand_fastof.py without Ryu.

Why: on the testbed the controller receives every flow table every 100 ms (about a
thousand reactive rules per switch with background traffic) and a Packet-In for every
new flow. Ryu's generic parsers (OFPFlowStats.parser with OFPMatch / OFPInstruction
objects, ryu.lib.packet.Packet) cost tens of microseconds per entry, so flow statistics
alone took more than one CPU core and every reply missed its 100 ms tick. The parsers
below handle the subset of OpenFlow the testbed produces with struct only; anything
else (other match fields, other actions) returns None and the caller uses Ryu's parser
for that entry, so the result is always the same as Ryu's.

* parse_flow_stats(buf, offset) -> FlowStatsEntry | None : one ofp_flow_stats entry of
  a multipart flow-stats reply. ``match`` is a dict with Ryu's field names and value
  forms (addresses as text, masked values as (value, mask)); ``instructions`` are small
  objects with the attributes dtcg_ryu.actions_of() reads (actions[].port, table_id,
  meter_id).
* ipv4_five_tuple(frame) -> (src, dst, proto, sport, dport) | None : IPv4 header of an
  Ethernet frame (no VLAN tag); ports are None for non-TCP/UDP packets and for
  non-first fragments.
* TemplateCache: with parse_flow_stats(buf, offset, cache) a rule is decoded only the first
  time it is seen. A rule keeps its match, instructions, priority, cookie, timeouts and table
  from poll to poll; only the duration and the packet / byte counters change. The decoded
  static part (FlowTemplate, shared by the entries of every later poll of the same rule) is
  found by those bytes, so the entries are the same as without the cache.
"""
import socket
import struct
import time

# ofp_flow_stats without match: length, table_id, pad, duration_sec, duration_nsec, priority,
# idle_timeout, hard_timeout, flags, pad(4), cookie, packet_count, byte_count
_FS_HDR = struct.Struct("!HBxIIHHHH4xQQQ")
_FS_HDR_SIZE = _FS_HDR.size                 # 48
_MATCH_HDR = struct.Struct("!HH")           # type, length (without padding)
_OXM_HDR = struct.Struct("!HBB")            # class, field << 1 | hasmask, length
_INST_HDR = struct.Struct("!HH")            # type, len
_ACT_HDR = struct.Struct("!HH")
_ACT_OUTPUT = struct.Struct("!HHIH6x")      # type, len, port, max_len
_U8 = struct.Struct("!B")
_U16 = struct.Struct("!H")
_U32 = struct.Struct("!I")
_U64 = struct.Struct("!Q")

OFPXMC_OPENFLOW_BASIC = 0x8000
OFPMT_OXM = 1
OFPIT_GOTO_TABLE = 1
OFPIT_WRITE_ACTIONS = 3
OFPIT_APPLY_ACTIONS = 4
OFPIT_CLEAR_ACTIONS = 5
OFPIT_METER = 6
OFPAT_OUTPUT = 0


def _mac(b):
    return ":".join("%02x" % x for x in bytes(b))


def _ip4(b):
    return socket.inet_ntoa(bytes(b))


# OXM basic field -> (Ryu name, payload size, decoder). Only fields whose Ryu value form is
# reproduced exactly; any other field makes the entry fall back to Ryu's parser.
_U8D = lambda b: b[0]                                   # noqa: E731
_U16D = lambda b: _U16.unpack_from(b, 0)[0]             # noqa: E731
_U32D = lambda b: _U32.unpack_from(b, 0)[0]             # noqa: E731
_U64D = lambda b: _U64.unpack_from(b, 0)[0]             # noqa: E731
OXM_FIELDS = {
    0: ("in_port", 4, _U32D),
    1: ("in_phy_port", 4, _U32D),
    2: ("metadata", 8, _U64D),
    3: ("eth_dst", 6, _mac),
    4: ("eth_src", 6, _mac),
    5: ("eth_type", 2, _U16D),
    8: ("ip_dscp", 1, _U8D),
    9: ("ip_ecn", 1, _U8D),
    10: ("ip_proto", 1, _U8D),
    11: ("ipv4_src", 4, _ip4),
    12: ("ipv4_dst", 4, _ip4),
    13: ("tcp_src", 2, _U16D),
    14: ("tcp_dst", 2, _U16D),
    15: ("udp_src", 2, _U16D),
    16: ("udp_dst", 2, _U16D),
    17: ("sctp_src", 2, _U16D),
    18: ("sctp_dst", 2, _U16D),
    19: ("icmpv4_type", 1, _U8D),
    20: ("icmpv4_code", 1, _U8D),
    21: ("arp_op", 2, _U16D),
    22: ("arp_spa", 4, _ip4),
    23: ("arp_tpa", 4, _ip4),
    24: ("arp_sha", 6, _mac),
    25: ("arp_tha", 6, _mac),
}


class OutputAction(object):
    __slots__ = ("type", "len", "port", "max_len")

    def __init__(self, port, max_len):
        self.type = OFPAT_OUTPUT
        self.len = 16
        self.port = port
        self.max_len = max_len


class ActionsInstruction(object):
    __slots__ = ("type", "len", "actions")

    def __init__(self, type_, len_, actions):
        self.type = type_
        self.len = len_
        self.actions = actions


class GotoTableInstruction(object):
    __slots__ = ("type", "len", "table_id")

    def __init__(self, table_id):
        self.type = OFPIT_GOTO_TABLE
        self.len = 8
        self.table_id = table_id


class MeterInstruction(object):
    __slots__ = ("type", "len", "meter_id")

    def __init__(self, meter_id):
        self.type = OFPIT_METER
        self.len = 8
        self.meter_id = meter_id


class FlowStatsEntry(object):
    """Same attributes as Ryu's OFPFlowStats (match is a plain dict: .items() / .get() work).
    ``tpl`` is the FlowTemplate the entry shares with earlier polls of the same rule (None
    without a cache); match and instructions of entries with a template are shared, read-only."""
    __slots__ = ("length", "table_id", "duration_sec", "duration_nsec", "priority", "idle_timeout",
                 "hard_timeout", "flags", "cookie", "packet_count", "byte_count", "match", "instructions",
                 "tpl")


class FlowTemplate(object):
    """Decoded static part of a rule: match dict and instruction objects; ``frag`` belongs to
    the caller (dtcg_ryu keeps the JSON text of the static fields of the row there)."""
    __slots__ = ("match", "instructions", "frag")

    def __init__(self, match, instructions):
        self.match = match
        self.instructions = instructions
        self.frag = None


class TemplateCache(object):
    """FlowTemplates by the static bytes of a rule (table, priority, timeouts, flags, cookie,
    match and instructions).

    Bounded in time and size, in two generations: a template is kept while its rule is seen at
    least once per ``period_s`` (a switch's flow table is polled every few hundred ms, so a rule
    that still exists is seen again long before), and the cache never holds more than
    ``max_templates`` (a new generation starts when the current one is full; the templates of the
    previous one are kept as long as they are seen again)."""

    def __init__(self, period_s=10.0, max_templates=80000, clock=None):
        self.period_s = float(period_s)
        self.half = max(1, int(max_templates) // 2)
        self.clock = clock or time.monotonic
        self.cur = {}
        self.old = {}
        self.t_new = self.clock()
        self.hits = 0
        self.misses = 0
        self.generations = 0

    def __len__(self):
        return len(self.cur) + len(self.old)

    def get(self, key):
        t = self.cur.get(key)
        if t is None:
            t = self.old.pop(key, None)
            if t is None:
                return None
            self.cur[key] = t
        self.hits += 1
        return t

    def put(self, key, tpl):
        self.misses += 1
        if len(self.cur) >= self.half or self.clock() - self.t_new >= self.period_s:
            self.old = self.cur
            self.cur = {}
            self.t_new = self.clock()
            self.generations += 1
        self.cur[key] = tpl

    def stats(self):
        n = self.hits + self.misses
        return {"templates": len(self), "hits": self.hits, "misses": self.misses,
                "hit_share": round(self.hits / n, 4) if n else None, "generations": self.generations}


def parse_match(buf, offset):
    """(dict, padded length) of an ofp_match at offset, or None if a field is not supported."""
    mtype, mlen = _MATCH_HDR.unpack_from(buf, offset)
    if mtype != OFPMT_OXM or mlen < 4:
        return None
    end = offset + mlen
    pos = offset + 4
    out = {}
    while pos + 4 <= end:
        cls, fh, plen = _OXM_HDR.unpack_from(buf, pos)
        pos += 4
        if cls != OFPXMC_OPENFLOW_BASIC:
            return None
        spec = OXM_FIELDS.get(fh >> 1)
        if spec is None:
            return None
        name, size, dec = spec
        hasmask = fh & 1
        if plen != size * (2 if hasmask else 1) or pos + plen > end:
            return None
        if hasmask:
            out[name] = (dec(buf[pos:pos + size]), dec(buf[pos + size:pos + 2 * size]))
        else:
            out[name] = dec(buf[pos:pos + size])
        pos += plen
    if pos != end:
        return None
    return out, (mlen + 7) // 8 * 8


def parse_instructions(buf, offset, length):
    """List of instruction objects, or None if an instruction / action is not supported."""
    out = []
    pos, end = offset, offset + length
    while pos < end:
        itype, ilen = _INST_HDR.unpack_from(buf, pos)
        if ilen < 8 or pos + ilen > end:
            return None
        if itype in (OFPIT_APPLY_ACTIONS, OFPIT_WRITE_ACTIONS):
            acts = []
            apos, aend = pos + 8, pos + ilen
            while apos < aend:
                atype, alen = _ACT_HDR.unpack_from(buf, apos)
                if atype != OFPAT_OUTPUT or alen != 16 or apos + alen > aend:
                    return None
                _, _, port, max_len = _ACT_OUTPUT.unpack_from(buf, apos)
                acts.append(OutputAction(port, max_len))
                apos += alen
            out.append(ActionsInstruction(itype, ilen, acts))
        elif itype == OFPIT_GOTO_TABLE:
            out.append(GotoTableInstruction(buf[pos + 4]))
        elif itype == OFPIT_METER:
            out.append(MeterInstruction(_U32.unpack_from(buf, pos + 4)[0]))
        else:
            return None
        pos += ilen
    return out


def parse_flow_stats(buf, offset, cache=None):
    """One ofp_flow_stats entry at offset (see module doc); None = use Ryu's parser. With a
    TemplateCache the static part of a rule seen before is taken from the cache."""
    try:
        (length, table_id, dsec, dnsec, prio, idle, hard, flags, cookie, pkts,
         nbytes) = _FS_HDR.unpack_from(buf, offset)
        if cache is not None:
            if length < _FS_HDR_SIZE + 8 or offset + length > len(buf):
                return None
            key = (table_id, prio, idle, hard, flags, cookie, bytes(buf[offset + _FS_HDR_SIZE:offset + length]))
            tpl = cache.get(key)
            if tpl is not None:
                e = FlowStatsEntry()
                e.length = length
                e.table_id = table_id
                e.duration_sec = dsec
                e.duration_nsec = dnsec
                e.priority = prio
                e.idle_timeout = idle
                e.hard_timeout = hard
                e.flags = flags
                e.cookie = cookie
                e.packet_count = pkts
                e.byte_count = nbytes
                e.match = tpl.match
                e.instructions = tpl.instructions
                e.tpl = tpl
                return e
        m = parse_match(buf, offset + _FS_HDR_SIZE)
        if m is None:
            return None
        match, mlen = m
        ioff = offset + _FS_HDR_SIZE + mlen
        insts = parse_instructions(buf, ioff, offset + length - ioff)
        if insts is None:
            return None
    except (struct.error, IndexError, OSError, ValueError):
        return None
    tpl = None
    if cache is not None:
        tpl = FlowTemplate(match, insts)
        cache.put(key, tpl)
    e = FlowStatsEntry()
    e.length = length
    e.table_id = table_id
    e.duration_sec = dsec
    e.duration_nsec = dnsec
    e.priority = prio
    e.idle_timeout = idle
    e.hard_timeout = hard
    e.flags = flags
    e.cookie = cookie
    e.packet_count = pkts
    e.byte_count = nbytes
    e.match = match
    e.instructions = insts
    e.tpl = tpl
    return e


_TS = struct.Struct("!B3xIQQ")              # ofp_table_stats: table_id, pad, active, lookup, matched
_TS_SIZE = _TS.size                          # 24


class TableStatsTotal(object):
    """All entries of a table-stats reply from offset to the end of the message, summed: what the
    testbed uses of them (active entries over all tables). ``length`` covers every entry, so Ryu's
    multipart loop takes it as one body element and stops."""
    __slots__ = ("length", "tables", "active_count", "lookup_count", "matched_count")


def parse_table_stats_total(buf, offset):
    """TableStatsTotal of the ofp_table_stats entries in buf[offset:], or None if the rest of the
    message is not a whole number of entries."""
    n = len(buf) - offset
    if n <= 0 or n % _TS_SIZE:
        return None
    active = lookup = matched = 0
    count = 0
    for _tid, a, lk, mt in _TS.iter_unpack(bytes(buf[offset:])):
        active += a
        lookup += lk
        matched += mt
        count += 1
    t = TableStatsTotal()
    t.length = n
    t.tables = count
    t.active_count = active
    t.lookup_count = lookup
    t.matched_count = matched
    return t


# ------------------------------------------------------------------ message builders
# Byte-for-byte what Ryu's OFPFlowMod / OFPPacketOut produce for the testbed's reactive
# rules (OXM fields in field-number order, as Ryu serialises them; output max_len = OFPCML_MAX).
_OFP_HDR = struct.Struct("!BBHI")                  # version, type, length, xid
_FLOW_MOD = struct.Struct("!QQBBHHHIIIH2x")        # cookie ... flags (ofp_flow_mod without match)
_PACKET_OUT = struct.Struct("!IIH6x")              # buffer_id, in_port, actions_len
OFP_VERSION = 4
OFPT_PACKET_OUT = 13
OFPT_FLOW_MOD = 14
OFPFC_ADD = 0
OFP_NO_BUFFER = 0xFFFFFFFF
OFPP_ANY = 0xFFFFFFFF
OFPG_ANY = 0xFFFFFFFF
OFPCML_MAX = 0xFFE5
_ETH_IPV4 = b"\x08\x00"


def _tlv(field, payload):
    return struct.pack("!HBB", OFPXMC_OPENFLOW_BASIC, field << 1, len(payload)) + payload


def ipv4_match(in_port, src, dst, proto, sport=None, dport=None):
    """ofp_match of a reactive rule: in_port, eth_type IPv4, ip_proto, addresses and, for
    TCP / UDP with known ports, the ports."""
    tlvs = [_tlv(0, _U32.pack(in_port)), _tlv(5, _ETH_IPV4), _tlv(10, _U8.pack(proto)),
            _tlv(11, socket.inet_aton(src)), _tlv(12, socket.inet_aton(dst))]
    if sport is not None and dport is not None:
        if proto == 6:
            tlvs += [_tlv(13, _U16.pack(sport)), _tlv(14, _U16.pack(dport))]
        elif proto == 17:
            tlvs += [_tlv(15, _U16.pack(sport)), _tlv(16, _U16.pack(dport))]
    body = b"".join(tlvs)
    length = 4 + len(body)
    return _MATCH_HDR.pack(OFPMT_OXM, length) + body + b"\0" * ((length + 7) // 8 * 8 - length)


def output_action(port, max_len=OFPCML_MAX):
    return _ACT_OUTPUT.pack(OFPAT_OUTPUT, 16, port, max_len)


def apply_output(port):
    """Instruction list "apply-actions: output:port"."""
    return struct.pack("!HH4x", OFPIT_APPLY_ACTIONS, 24) + output_action(port)


def flow_mod_add(xid, cookie, table_id, priority, match, instructions, idle_timeout=0, hard_timeout=0, flags=0):
    """OFPT_FLOW_MOD (command ADD, no buffer, any out port / group) from encoded match and
    instructions."""
    body = _FLOW_MOD.pack(cookie, 0, table_id, OFPFC_ADD, idle_timeout, hard_timeout, priority, OFP_NO_BUFFER,
                          OFPP_ANY, OFPG_ANY, flags) + match + instructions
    return _OFP_HDR.pack(OFP_VERSION, OFPT_FLOW_MOD, 8 + len(body), xid) + body


def packet_out(xid, in_port, out_port, data):
    """OFPT_PACKET_OUT of a whole frame (no buffer) with one output action."""
    act = output_action(out_port)
    body = _PACKET_OUT.pack(OFP_NO_BUFFER, in_port, len(act)) + act + bytes(data)
    return _OFP_HDR.pack(OFP_VERSION, OFPT_PACKET_OUT, 8 + len(body), xid) + body


def ipv4_five_tuple(frame):
    """(src, dst, proto, sport, dport) of an untagged Ethernet / IPv4 frame, else None."""
    if len(frame) < 34 or frame[12] != 0x08 or frame[13] != 0x00:
        return None
    vihl = frame[14]
    if vihl >> 4 != 4:
        return None
    ihl = (vihl & 0x0F) * 4
    if ihl < 20 or len(frame) < 14 + ihl:
        return None
    proto = frame[23]
    src = socket.inet_ntoa(bytes(frame[26:30]))
    dst = socket.inet_ntoa(bytes(frame[30:34]))
    sport = dport = None
    frag = _U16.unpack_from(frame, 20)[0] & 0x1FFF
    l4 = 14 + ihl
    if proto in (6, 17) and frag == 0 and len(frame) >= l4 + 4:
        sport, dport = struct.unpack_from("!HH", frame, l4)
    return src, dst, proto, sport, dport
