"""Offline timing of the Ryu app's work per snapshot on the flow tables of a recorded run (Ryu venv).

The heaviest snapshot among the first --scan lines of a run's raw recording (or the one with --seq)
is taken; its flow tables are encoded as OpenFlow 1.3 flow-stats entries (recordings of format 2
carry them already), split into multipart replies of at most 64 kB as OVS sends them, parsed by
Ryu's own message parser and handed to the app's handlers, which assemble and send the snapshot
(to a fake socket). Every round is timed; the first rounds fill the caches.

    ~/ryu-venv/bin/python stand/scripts/ryu_bench.py runs/stand/v2s/r06 --switches s1
    ~/ryu-venv/bin/python stand/scripts/ryu_bench.py runs/stand/v2s/r06 --wire json --flow-cache --compress 1

--wire binary|json (DTCG_FLOW_WIRE), --flow-cache (json only), --compress auto|0|1 (DTCG_WIRE_COMPRESS;
auto = uncompressed, the fake collector is on 127.0.0.1). Output: per round the milliseconds of the
parse of the replies (Ryu's message parser and the app's body parser) and of the handlers (the reply
that completes the round also assembles, encodes and sends the snapshot), and the time per rule.
"""
import argparse
import base64
import gzip
import json
import os
import socket
import struct
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "stand", "ryu_app"))


def args_():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run", help="run directory with snapshots.jsonl.gz (and scenario.jsonl)")
    ap.add_argument("--inventory", default=None, help="default: runs/stand/inventory_<topology>.json")
    ap.add_argument("--seq", type=int, default=None, help="snapshot number (default: the heaviest one scanned)")
    ap.add_argument("--scan", type=int, default=6000, help="lines of the recording to scan for the heaviest one")
    ap.add_argument("--switches", default=None, help="only these flow tables, e.g. s1,s3")
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--wire", choices=("binary", "json"), default="binary")
    ap.add_argument("--flow-cache", action="store_true")
    ap.add_argument("--compress", default="auto")
    return ap.parse_args()


A = args_()
os.environ["DTCG_QDISC"] = "0"
os.environ["DTCG_DELAY_PROBE_S"] = "0"
os.environ["DTCG_FLOW_POLL_EVERY"] = "1"
os.environ["DTCG_WIRE_COMPRESS"] = A.compress


def pick_snapshot():
    best = None
    with gzip.open(os.path.join(A.run, "snapshots.jsonl.gz"), "rt") as fh:
        for i, line in enumerate(fh):
            sn = json.loads(line)["snapshot"]
            if A.seq is not None:
                if sn["seq"] == A.seq:
                    return sn
                continue
            n = sum(len(sw["flows"]) if isinstance(sw.get("flows"), list) else len(sw.get("flows_of") or "") // 160
                    for sw in sn["switches"])
            if best is None or n > best[0]:
                best = (n, sn)
            if i >= A.scan:
                break
    if best is None:
        sys.exit("no snapshot found")
    return best[1]


def topology_of(run):
    try:
        with open(os.path.join(run, "scenario.jsonl")) as fh:
            for line in fh:
                e = json.loads(line)
                if e.get("event") == "run_start" and e.get("topology"):
                    return e["topology"]
    except OSError:
        pass
    return "fig3_1"


SNAP = pick_snapshot()
INV = A.inventory or os.path.join(REPO, "runs", "stand", "inventory_%s.json" % topology_of(A.run))
os.environ["DTCG_INVENTORY"] = INV

import dtcg_fastof as F  # noqa: E402
import dtcg_ryu as R  # noqa: E402
from ryu.controller import ofp_event  # noqa: E402
from ryu.ofproto import ofproto_parser, ofproto_v1_3, ofproto_v1_3_parser  # noqa: E402

R.hub.spawn = lambda *a, **k: None
R.hub.spawn_after = lambda *a, **k: None
if A.wire == "binary":
    R.use_flow_wire_binary()
else:
    R.use_flow_cache(A.flow_cache)

# ----------------------------------------------------------------- rows -> OpenFlow entries
NAME2OXM = {v[0]: (k, v[1]) for k, v in F.OXM_FIELDS.items()}
SPECIAL = {"controller": 0xFFFFFFFD, "in_port": 0xFFFFFFF8, "flood": 0xFFFFFFFB, "normal": 0xFFFFFFFA}


def enc_value(name, size, v):
    if name in ("ipv4_src", "ipv4_dst", "arp_spa", "arp_tpa"):
        return socket.inet_aton(v)
    if isinstance(v, str) and ":" in v:
        return bytes.fromhex(v.replace(":", ""))
    return int(v).to_bytes(size, "big")


def enc_entry(row, bump):
    m, prio, cookie, pk, nb, ds, dns, idle, hard, table, acts, _ports = row
    tlvs = b""
    for name, v in m.items():
        num, size = NAME2OXM[name]
        if isinstance(v, list):
            pl = enc_value(name, size, v[0]) + enc_value(name, size, v[1])
            tlvs += struct.pack("!HBB", 0x8000, num << 1 | 1, len(pl)) + pl
        else:
            pl = enc_value(name, size, v)
            tlvs += struct.pack("!HBB", 0x8000, num << 1, len(pl)) + pl
    n = 4 + len(tlvs)
    body = struct.pack("!HH", 1, n) + tlvs + b"\0" * ((n + 7) // 8 * 8 - n)
    outs = b""
    insts = b""
    for a in acts:
        kind, _, arg = a.partition(":")
        if kind == "output":
            outs += F.output_action(SPECIAL.get(arg) or int(arg))
        elif kind == "meter":
            insts += struct.pack("!HHI", 6, 8, int(arg))
        elif kind == "setfield":
            outs += struct.pack("!HH", 25, 16) + struct.pack("!HBB", 0x8000, 3 << 1, 6) + b"\x02" * 6 + b"\0\0"
    if outs:
        insts += struct.pack("!HH4x", 4, 8 + len(outs)) + outs
    for a in acts:
        if a.startswith("goto:"):
            insts += struct.pack("!HHB3x", 1, 8, int(a[5:]))
    body += insts
    return struct.pack("!HBxIIHHHH4xQQQ", 48 + len(body), table, ds + bump, dns, prio, idle, hard, 0, cookie,
                       pk + bump, nb + 100 * bump) + body


def entries_of(sw, bump):
    if isinstance(sw.get("flows"), list):
        return [enc_entry(r, bump) for r in sw["flows"]]
    data = base64.b64decode(sw["flows_of"])
    out, off = [], 0
    while off < len(data):
        n = struct.unpack_from("!H", data, off)[0]
        e = bytearray(data[off:off + n])
        struct.pack_into("!I", e, 4, struct.unpack_from("!I", e, 4)[0] + bump)          # duration
        struct.pack_into("!Q", e, 32, struct.unpack_from("!Q", e, 32)[0] + bump)        # packets
        out.append(bytes(e))
        off += n
    return out


def multipart(xid, mp_type, entries, limit=65535):
    chunks, cur, size = [], [], 16
    for e in entries:
        if cur and size + len(e) > limit:
            chunks.append(cur)
            cur, size = [], 16
        cur.append(e)
        size += len(e)
    chunks.append(cur)
    return [struct.pack("!BBHI", 4, 19, 16 + sum(map(len, ch)), xid) +
            struct.pack("!HH4x", mp_type, int(i < len(chunks) - 1)) + b"".join(ch) for i, ch in enumerate(chunks)]


class FakeDP(object):
    def __init__(self, dpid):
        self.id, self.ofproto, self.ofproto_parser, self.xid, self.sent = dpid, ofproto_v1_3, ofproto_v1_3_parser, 0, []

    def set_xid(self, msg):
        self.xid = (self.xid + 1) & self.ofproto.MAX_XID
        msg.set_xid(self.xid)

    def send_msg(self, msg):
        self.sent.append(msg)

    def send(self, buf):
        self.sent.append(buf)


class FakeSock(object):
    def __init__(self):
        self.n = self.bytes = 0

    def sendto(self, d, addr):
        self.n += 1
        self.bytes += len(d)


class Wsgi(object):
    def register(self, *a, **k):
        pass


def main():
    want = set(A.switches.split(",")) if A.switches else None
    tables = {sw["name"]: sw for sw in SNAP["switches"]
              if ("flows" in sw or "flows_of" in sw) and (want is None or sw["name"] in want)}
    app = R.DtcgRyu(wsgi=Wsgi())
    app.proc, app.sock = None, FakeSock()
    app.dps = {d: FakeDP(d) for d in app.sw_name}
    events = {"flow": ofp_event.EventOFPFlowStatsReply, "port": ofp_event.EventOFPPortStatsReply,
              "table": ofp_event.EventOFPTableStatsReply}
    n_rows = sum(len(entries_of(sw, 0)) for sw in tables.values())
    print("%s, snapshot %d: %s, %d rules; wire %s%s, %s" % (
        A.run, SNAP["seq"], {k: len(entries_of(v, 0)) for k, v in tables.items()}, n_rows, A.wire,
        " (cache on)" if A.wire == "json" and A.flow_cache else "", "zlib" if app.wire_compress else "uncompressed"))
    for rnd in range(A.rounds):
        k = 1000 + rnd
        for dp in app.dps.values():
            dp.sent = []
        app._start_round(k, k * 0.1)
        replies = []
        for d, dp in sorted(app.dps.items()):
            name = app.sw_name[d]
            for req in dp.sent:
                key = app.xid_round.get((d, getattr(req, "xid", None)))
                if key is None:
                    continue
                kind = key[1]
                if kind == "flow":
                    ents, mp = (entries_of(tables[name], rnd) if name in tables else []), 1
                elif kind == "table":
                    ents, mp = [struct.pack("!B3xIQQ", i, 0, i, i) for i in range(254)], 3
                else:
                    ports = sorted(int(p) for p in app.inv["switches"][name]["ports"])
                    ents, mp = [struct.pack("!I4xQQQQQQQQQQQQII", p, k * p, k, 99 * k, 98 * k, 0, 0, 0, 0, 0, 0,
                                            0, 0, 5, 0) for p in ports + [0xFFFFFFFE]], 4
                for buf in multipart(req.xid, mp, ents):
                    replies.append((kind, buf, dp))
        parse_s = handle_s = 0.0
        n0, b0 = app.sock.n, app.sock.bytes
        for kind, buf, dp in replies:
            a = time.perf_counter()
            version, msg_type, msg_len, xid = ofproto_parser.header(buf)
            msg = ofproto_parser.msg(dp, version, msg_type, msg_len, xid, bytearray(buf))
            b = time.perf_counter()
            getattr(app, kind + "_stats_reply")(events[kind](msg))
            parse_s += b - a
            handle_s += time.perf_counter() - b
        r = app.rounds.get(k)
        if r is not None and not r.done:
            t = time.perf_counter()
            app._finish_round(k)
            handle_s += time.perf_counter() - t
        total = parse_s + handle_s
        print("round %d: parse %.1f ms, handlers + snapshot %.1f ms, total %.1f ms (%.2f us per rule); "
              "%d datagrams, %.2f MB" % (rnd, 1e3 * parse_s, 1e3 * handle_s, 1e3 * total, 1e6 * total / max(1, n_rows),
                                         app.sock.n - n0, (app.sock.bytes - b0) / 1e6))


if __name__ == "__main__":
    main()
