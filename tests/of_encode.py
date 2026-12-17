"""Flow rows (the Ryu app's JSON rows) -> OpenFlow 1.3 flow-stats entries, as a switch sends them: the
input of the collector's binary flow tables (format dtcg-snapshot-2, "flows_of") in the tests."""
import base64
import socket
import struct

from dt_catgard.collector.ofbin import ACTION_NAMES, OXM_FIELDS


def of_value(name, size, v):
    if name in ("ipv4_src", "ipv4_dst", "arp_spa", "arp_tpa"):
        return socket.inet_aton(v)
    if name in ("ipv6_src", "ipv6_dst", "ipv6_nd_target"):
        return socket.inet_pton(socket.AF_INET6, v)
    if isinstance(v, str) and ":" in v:
        return bytes.fromhex(v.replace(":", ""))
    return int(v).to_bytes(size, "big")


def of_entry(row):
    """ofp_flow_stats entry (OpenFlow 1.3 bytes) of a compact row in Ryu's value forms."""
    by_name = {v[0]: (k, v[1]) for k, v in OXM_FIELDS.items()}
    m, prio, cookie, pc, bc, ds, dns, idle, hard, table, acts, _ports = row
    tlvs = b""
    for name, v in m.items():
        num, size = by_name[name]
        if isinstance(v, list):
            pl = of_value(name, size, v[0]) + of_value(name, size, v[1])
            tlvs += struct.pack("!HBB", 0x8000, num << 1 | 1, len(pl)) + pl
        else:
            pl = of_value(name, size, v)
            tlvs += struct.pack("!HBB", 0x8000, num << 1, len(pl)) + pl
    n = 4 + len(tlvs)
    match = struct.pack("!HH", 1, n) + tlvs + b"\0" * ((n + 7) // 8 * 8 - n)
    special = {"controller": 0xFFFFFFFD, "in_port": 0xFFFFFFF8, "flood": 0xFFFFFFFB, "normal": 0xFFFFFFFA}
    code = {v: k for k, v in ACTION_NAMES.items()}
    insts, pending = b"", b""

    def flush(p):
        return struct.pack("!HH4x", 4, 8 + len(p)) + p if p else b""
    for a in acts:
        kind, _, arg = a.partition(":")
        if kind == "output":
            pending += struct.pack("!HHIH6x", 0, 16, special.get(arg) or int(arg), 0xFFE5)
        elif kind in ("goto", "meter"):
            insts += flush(pending)
            pending = b""
            insts += struct.pack("!HHB3x", 1, 8, int(arg)) if kind == "goto" else struct.pack("!HHI", 6, 8, int(arg))
        elif kind == "setfield":
            pending += struct.pack("!HH", 25, 16) + struct.pack("!HBB", 0x8000, 3 << 1, 6) + b"\x02" * 6 + b"\0" * 2
        else:
            pending += struct.pack("!HHI", code[kind], 8, 0)
    insts += flush(pending)
    body = match + insts
    return struct.pack("!HBxIIHHHH4xQQQ", 48 + len(body), table, ds, dns, prio, idle, hard, 0, cookie, pc, bc) + body


def flows_of(rows):
    """The "flows_of" value of a switch whose flow table is ``rows``."""
    return base64.b64encode(b"".join(of_entry(r) for r in rows)).decode("ascii")
