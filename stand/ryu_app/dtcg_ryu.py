"""DT-CATGARD Ryu application (Ryu 4.34, OpenFlow 1.3) -- testbed controller and telemetry source.

Run (in the Ryu venv, Python 3.9; see stand/README.md):

    DTCG_INVENTORY=runs/inventory_fig3_1.json DTCG_COLLECTOR=127.0.0.1:9500 \
        ryu-manager --observe-links --wsapi-port 8080 stand/ryu_app/dtcg_ryu.py

STANDALONE: this file must not import dt_catgard (it runs under ryu-manager in a
separate venv). Shared helpers live in dtcg_common.py next to it.

What it does
  * Two flow tables. Table 0 -- policy: approved segmentation ACL, rules installed
    through the REST API, default "goto table 1". Table 1 -- forwarding: reactive
    per-flow rules (priority 10, idle timeout) and the table-miss rule (to the
    controller). Response rules with priority < 10 go to table 1, where reactive
    rules win, so they see table-miss traffic only (as the response module assumes).
  * Reactive forwarding of IPv4 flows along the model's paths (inventory "paths", the
    paths of Topology.path; shortest path in the current graph when a link of the path is
    down or the inventory has none) over the LLDP topology from
    ryu.topology with --observe-links, inventory links as fallback; match on
    in_port + 5-tuple (ICMP / other IP: addresses + ip_proto); proxy ARP from the
    inventory; IPv6 dropped.
  * Counts Packet-In and Flow-Mod (messages and bytes) per switch, IPv4 table
    misses that got no rule (unknown destination / full table) by address pair.
  * Every 100 ms on a grid of the clock (grid point k at k * 0.1 s) it requests
    flow / port / table statistics and an echo from every switch, assembles one
    snapshot when all replies arrived or at the deadline, and sends it to the
    collector as UDP (JSON in chunks, zlib-compressed unless the collector is on this
    machine; format dtcg-snapshot-2, flow tables as the switches' OpenFlow entries, or
    dtcg-snapshot-1 with DTCG_FLOW_WIRE=json).
  * Link delays: probe frames between switches (Packet-Out -> Packet-In) and ARP
    probes to hosts, corrected by the echo round trips.
  * REST API (ryu.app.wsgi): POST /dtcg/policy, POST /dtcg/rollback, GET /dtcg/state.

Configuration: environment variables (or a JSON file named by DTCG_CONFIG with the
same keys in lower case without the prefix, e.g. {"collector": "10.0.0.9:9500"}):
  DTCG_INVENTORY        inventory JSON written by stand/mininet/topo.py (required)
  DTCG_COLLECTOR        host:port of the collector (default 127.0.0.1:9500)
  DTCG_MIRROR           host:port[,host:port ...]: also send every snapshot there (e.g. the stand's
                        responder, stand/scripts/responder.py; default: none)
  DTCG_POLL_MS          telemetry tick (default 100)
  DTCG_DEADLINE_MS      snapshot deadline after the grid point (default 30, so that the
                        message reaches the twin within TwinCfg.deadline_ms = 50 ms with room
                        for the collector's processing)
  DTCG_FLOW_POLL_EVERY  flow statistics of each switch every k ticks, switches in turn (default 3;
                        ASSUMPTION, see below; port / table statistics and counters: every tick)
  DTCG_MODEL_PATHS      1 = route along the inventory's "paths" (default); 0 = shortest path
                        with the first switch in name order (before 16.10.2026: in scaled_10x50
                        every flow between edge switches crossed the core s1, none s2)
  DTCG_IDLE_TIMEOUT     idle timeout of reactive rules, s (default 10)
  DTCG_MISS_TOP         table-miss pairs reported explicitly (default 256)
  DTCG_DELAY_PROBE_S    period of delay probes, s (default 1.0; 0 = off)
  DTCG_DELAY_MAX_AGE_S  delay measurements older than this are not reported (default 3)
  DTCG_QDISC            1 = read egress queue backlog / drops with `tc -s qdisc` (default 1)
  DTCG_INSPECT_HOST     host that receives "redirect"ed traffic (default: first host)
  DTCG_REQUEST_TIMEOUT_S an unanswered stats request is given up after this (default 2); until
                        then no new request of the same kind is sent to that switch
  DTCG_DEDUP_MS         packets of a flow whose rules were installed less than this ago are only
                        forwarded, not installed again (default 500)
  DTCG_FAST_PARSER      1 = dtcg_fastof parses flow statistics and IPv4 Packet-Ins and encodes the
                        reactive Flow-Mods and Packet-Outs (default 1; 0 = Ryu's own parsers and
                        message classes: the same bytes, several times slower)
  DTCG_FLOW_CACHE       1 = a rule of a flow table is decoded and turned into JSON once, at its first
                        poll; later polls only add the changed duration and counters (dtcg_fastof
                        TemplateCache; the snapshots are the same, checked against the plain path
                        every DTCG_FLOW_CHECK_EVERY-th snapshot, default 200, and the cache is switched
                        off at the first difference). Default 0 = as before 14.10.2026. The cache costs
                        memory (up to ~60 000 rules, about 1-1.5 kB each), which the controller's
                        mem_util feature sees; a series should use one setting throughout.
                        Only with DTCG_FLOW_WIRE=json.
  DTCG_FLOW_WIRE        binary = a flow table goes to the collector as the flow-stats entries the
                        switch sent (base64 in the switch's "flows_of", format dtcg-snapshot-2; the
                        collector decodes them into the same rows after the message of the tick,
                        dt_catgard.collector.ofbin), so the app decodes no rule (default since
                        16.10.2026: decoding and encoding the rows took ~1.8 us per rule, 25 ms for a
                        core switch of scaled_10x50, on the critical path of the snapshot);
                        json = rows decoded here (dtcg_fastof) and sent as JSON, as before
  DTCG_WIRE_COMPRESS    auto (default) = zlib only when the collector or a mirror (DTCG_MIRROR) is on
                        another machine; 1 / 0 = always / never (zlib level 1 cost ~1.2 us per rule,
                        17 ms for that switch)
  DTCG_GC               1 (default) = cyclic GC as in the collector: what exists at the start is frozen,
                        young-generation threshold 100 000 (the default 700 gave full collections of up
                        to 100 ms that found nothing to free); 0 = Python's defaults

Flow statistics with DTCG_FLOW_POLL_EVERY = k > 1 are requested from switch number i
(in name order) at the grid points with (k + i) mod k = 0, i.e. the switches take turns
and every snapshot carries the flow tables of about 1/k of the switches.
"""
import base64
import gc
import json
import math
import os
import re
import socket
import struct
import subprocess
import sys
import time
from collections import defaultdict, deque

from ryu.app.wsgi import ControllerBase, WSGIApplication, route
from ryu.base import app_manager
from ryu.controller import ofp_event
from ryu.controller.handler import CONFIG_DISPATCHER, DEAD_DISPATCHER, HANDSHAKE_DISPATCHER, MAIN_DISPATCHER, set_ev_cls
from ryu.lib import hub
from ryu.lib.packet import arp, ethernet, ipv4, packet
from ryu.ofproto import ofproto_v1_3, ofproto_v1_3_parser
from ryu.topology import event as topo_event
from webob import Response

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import dtcg_common as C  # noqa: E402
import dtcg_fastof as F  # noqa: E402

FAST_PARSER = os.environ.get("DTCG_FAST_PARSER", "1").strip().lower() not in ("0", "false", "no")
# flow tables to the collector as the switches' OpenFlow entries ("binary") or as JSON rows ("json")
FLOW_WIRE = os.environ.get("DTCG_FLOW_WIRE", "binary").strip().lower()
if FLOW_WIRE not in ("binary", "json"):
    raise ValueError("DTCG_FLOW_WIRE must be binary or json, not %r" % FLOW_WIRE)
FLOW_CACHE = FAST_PARSER and FLOW_WIRE == "json" and \
    os.environ.get("DTCG_FLOW_CACHE", "0").strip().lower() in ("1", "true", "yes")
# decoded rules of the flow tables (dtcg_fastof.TemplateCache); None = every rule decoded at every poll
FLOW_TEMPLATES = F.TemplateCache() if FLOW_CACHE else None


class _FastFlowStatsBody(object):
    """Body parser of flow-stats replies: dtcg_fastof for the entries it supports, Ryu's
    OFPFlowStats.parser for any other entry (same attributes either way)."""

    @staticmethod
    def parser(buf, offset):
        e = F.parse_flow_stats(buf, offset, FLOW_TEMPLATES)
        return e if e is not None else ofproto_v1_3_parser.OFPFlowStats.parser(buf, offset)


class _TableStatsTotalBody(object):
    """Body parser of table-stats replies with DTCG_FLOW_CACHE: one element with the sums over all
    tables (OVS reports all 254 tables of a switch every tick; the app only uses the sum of the
    active entries), Ryu's OFPTableStats.parser if the body is not a whole number of entries."""

    @staticmethod
    def parser(buf, offset):
        t = F.parse_table_stats_total(buf, offset)
        return t if t is not None else ofproto_v1_3_parser.OFPTableStats.parser(buf, offset)


class RawFlowStats(object):
    """The flow-stats entries of one multipart reply message, as bytes (DTCG_FLOW_WIRE=binary).
    ``length`` covers the rest of the message, so Ryu's multipart loop takes it as one body element."""
    __slots__ = ("length", "data")


class _RawFlowStatsBody(object):
    """Body parser of flow-stats replies with DTCG_FLOW_WIRE=binary: no rule is decoded here."""

    @staticmethod
    def parser(buf, offset):
        msg_len = struct.unpack_from("!H", buf, 2)[0]
        b = RawFlowStats()
        b.data = bytes(buf[offset:msg_len])
        b.length = msg_len - offset
        return b


_RYU_TABLE_STATS_BODY = ofproto_v1_3_parser.OFPTableStatsReply.cls_stats_body_cls
_RYU_FLOW_STATS_BODY = ofproto_v1_3_parser.OFPFlowStatsReply.cls_stats_body_cls


def use_flow_cache(on):
    """JSON flow rows (DTCG_FLOW_WIRE=json) with the flow-table cache and summed table statistics on or
    off, process-wide (an app reads the setting when it is created). ryu-manager takes it from
    DTCG_FLOW_WIRE / DTCG_FLOW_CACHE; this is for tests and benchmarks."""
    global FLOW_TEMPLATES, FLOW_WIRE
    FLOW_WIRE = "json"
    FLOW_TEMPLATES = F.TemplateCache() if on else None
    # OFPMultipartReply.parser builds the body with stats_type_cls.cls_stats_body_cls.parser
    ofproto_v1_3_parser.OFPFlowStatsReply.cls_stats_body_cls = _FastFlowStatsBody if FAST_PARSER \
        else _RYU_FLOW_STATS_BODY
    ofproto_v1_3_parser.OFPTableStatsReply.cls_stats_body_cls = _TableStatsTotalBody if on else _RYU_TABLE_STATS_BODY


def use_flow_wire_binary():
    """Flow tables as the switches' OpenFlow entries (DTCG_FLOW_WIRE=binary), process-wide, with summed
    table statistics; for tests and benchmarks (ryu-manager takes it from DTCG_FLOW_WIRE)."""
    global FLOW_TEMPLATES, FLOW_WIRE
    FLOW_WIRE = "binary"
    FLOW_TEMPLATES = None
    ofproto_v1_3_parser.OFPFlowStatsReply.cls_stats_body_cls = _RawFlowStatsBody
    ofproto_v1_3_parser.OFPTableStatsReply.cls_stats_body_cls = _TableStatsTotalBody


if FLOW_WIRE == "binary":
    use_flow_wire_binary()
else:
    use_flow_cache(FLOW_CACHE)

try:
    import psutil
except ImportError:  # pragma: no cover - psutil is optional
    psutil = None

ETH_IPV4 = 0x0800
ETH_ARP = 0x0806
ETH_IPV6 = 0x86DD
ETH_LLDP = 0x88CC
ETH_PROBE = 0x88B5            # IEEE local experimental ethertype: delay probes
PROBE_SRC_MAC = "02:dc:7c:00:00:01"
PROBE_DST_MAC = "02:dc:7c:00:00:02"
ARP_PROBE_MAC = "02:dc:7c:00:00:03"
ARP_PROBE_IP = "10.0.255.254"  # outside the host address range of the inventory

# cyclic GC thresholds with DTCG_GC=1 (dt_catgard.collector.service.GC_THRESHOLDS)
GC_THRESHOLDS = (100000, 50, 100)

# Token-bucket depth of a meter in seconds of its rate (burst_size = rate * METER_BURST_S packets): the
# depth the twin's evaluator gives a meter (dt_catgard.response.evaluator.METER_BURST_S; a test keeps the
# two equal). Without OFPMF_BURST Open vSwitch would take its own default burst for a PKTPS meter.
METER_BURST_S = 0.05

# Priority layout (must agree with dt_catgard.response.rules)
PRIO_TABLE_MISS = 0
PRIO_REACTIVE = 10
PRIO_IPV6_DROP = 2
PRIO_ACL = 30000              # ASSUMPTION: approved segmentation ACL (drop) ...
PRIO_ACL_ALLOW = 30001        # ... and its explicit allow entries
TABLE_POLICY = 0
TABLE_FWD = 1


def _cfg():
    cfg = {}
    path = os.environ.get("DTCG_CONFIG")
    if path and os.path.exists(path):
        with open(path) as fh:
            cfg.update({k.lower(): v for k, v in json.load(fh).items()})
    for k, v in os.environ.items():
        if k.startswith("DTCG_") and k != "DTCG_CONFIG":
            cfg[k[5:].lower()] = v
    return cfg


_dumps = json.JSONEncoder(separators=(",", ":")).encode     # = json.dumps(obj, separators=(",", ":"))


def _inst_key(insts):
    """Comparable form of a list of instructions (dtcg_fastof objects or Ryu's)."""
    out = []
    for i in insts:
        acts = tuple((type(a).__name__.replace("OFPAction", "").replace("Action", "").lower(),
                      getattr(a, "port", None), getattr(a, "max_len", None)) for a in getattr(i, "actions", ()))
        out.append((getattr(i, "type", None), getattr(i, "table_id", None), getattr(i, "meter_id", None), acts))
    return out


def _ip_proto_fields(proto, sport, dport):
    if proto == 6:
        return {"tcp_src": sport, "tcp_dst": dport}
    if proto == 17:
        return {"udp_src": sport, "udp_dst": dport}
    return {}


class _Round(object):
    def __init__(self, k, t_sent):
        self.k = k
        self.t_sent = t_sent
        self.expected = set()     # (dpid, kind)
        self.got = {}             # (dpid, kind) -> list of bodies
        self.counters = {}        # dpid -> dict of cumulative counters at t_sent
        self.done = False


class DtcgRyu(app_manager.RyuApp):
    OFP_VERSIONS = [ofproto_v1_3.OFP_VERSION]
    _CONTEXTS = {"wsgi": WSGIApplication}

    def __init__(self, *args, **kwargs):
        super(DtcgRyu, self).__init__(*args, **kwargs)
        cfg = _cfg()
        inv_path = cfg.get("inventory")
        if not inv_path:
            raise RuntimeError("DTCG_INVENTORY is not set (inventory JSON from stand/mininet/topo.py)")
        self.inv = C.load_inventory(inv_path)
        host, _, port = str(cfg.get("collector", "127.0.0.1:9500")).rpartition(":")
        self.collector = (host or "127.0.0.1", int(port))
        self.mirrors = []
        for item in str(cfg.get("mirror", "") or "").split(","):
            if item.strip():
                mh, _, mp = item.strip().rpartition(":")
                self.mirrors.append((mh or "127.0.0.1", int(mp)))
        wc = str(cfg.get("wire_compress", "auto")).strip().lower()
        if wc == "auto":
            # zlib only pays off on a real network: on one machine it costs ~1.2 us per rule
            # (the same datagrams go to the collector and to every mirror)
            self.wire_compress = not all(h in ("localhost", "::1") or h.startswith("127.")
                                         for h, _ in [self.collector] + self.mirrors)
        else:
            self.wire_compress = wc not in ("0", "false", "no")
        self.gc_tuned = str(cfg.get("gc", "1")).strip().lower() not in ("0", "false", "no")
        self.poll_s = float(cfg.get("poll_ms", 100)) / 1000.0
        # ASSUMPTION: 30 ms leaves ~20 ms for transport and feature computation before the
        # twin's decision deadline (TwinCfg.deadline_ms = 50 ms after the tick end); replies that
        # come later go into the next snapshot (first testbed series with 40 ms: 23 % of the
        # snapshots reached the twin after its deadline)
        self.deadline_s = float(cfg.get("deadline_ms", 30)) / 1000.0
        # ASSUMPTION: with the background traffic of table 2.4 a switch holds about a thousand reactive
        # rules; parsing all flow tables every 100 ms (in Ryu) and turning them into features (in the
        # collector) takes longer than the 50 ms the twin waits for a tick, so each switch's flow table
        # is requested every 3rd tick, in turn (the twin keeps a value for 2 ticks, so flow features
        # stay continuous and are refreshed every 300 ms)
        self.flow_every = max(1, int(cfg.get("flow_poll_every", 3)))
        self.idle_timeout = int(cfg.get("idle_timeout", 10))      # ASSUMPTION: 10 s (GeneratorCfg.idle_timeout_s)
        self.miss_top = int(cfg.get("miss_top", 256))
        self.probe_s = float(cfg.get("delay_probe_s", 1.0))
        self.delay_max_age = float(cfg.get("delay_max_age_s", 3.0))
        self.use_qdisc = str(cfg.get("qdisc", "1")) not in ("0", "false", "no")
        self.tcam_capacity = int(self.inv.get("tcam_capacity", 20000))
        # flow-table cache (DTCG_FLOW_CACHE): rows from cached JSON fragments while the checks agree
        self.flow_check_every = max(1, int(cfg.get("flow_check_every", 200)))
        self.flow_cache_used = self.flow_text_ok = FLOW_TEMPLATES is not None
        self.flow_check = {"snapshots_checked": 0, "replies_checked": 0, "mismatches": 0}
        self._flow_replies = 0
        self.flow_wire_binary = FLOW_WIRE == "binary"
        # binary flow tables: switches whose LLDP trap was noted, polls decoded while it was not
        self.lldp_seen = set()
        self.raw_note_polls = defaultdict(int)
        self.reply_ms = {}        # (dpid, kind, request time) -> ms until the reply was complete

        # inventory maps
        self.sw_name = {int(v["dpid"]): s for s, v in self.inv["switches"].items()}
        self.sw_dpid = {s: int(v["dpid"]) for s, v in self.inv["switches"].items()}
        self.port_nb = {s: {int(p): nb for p, nb in v["ports"].items()} for s, v in self.inv["switches"].items()}
        self.nb_port = {s: {nb: int(p) for p, nb in v["ports"].items()} for s, v in self.inv["switches"].items()}
        self.hosts = self.inv["hosts"]
        self.ip_host = {h["ip"]: name for name, h in self.hosts.items()}
        self.inspect_host = cfg.get("inspect_host") or sorted(self.hosts, key=lambda n: (len(n), n))[0]
        self.inv_links = set()    # (src, src_port, dst, dst_port), both directions
        for l in self.inv.get("links", []):
            self.inv_links.add((l["src"], int(l["src_port"]), l["dst"], int(l["dst_port"])))
            self.inv_links.add((l["dst"], int(l["dst_port"]), l["src"], int(l["src_port"])))
        self.lldp_links = set()   # discovered by ryu.topology, same tuple form
        self._adj_cache = self._adj_links = None
        self._path_cache = {}
        # switch paths of the model (inventory "paths"; DTCG_MODEL_PATHS=0: shortest path with the
        # first switch in name order, as before 16.10.2026)
        use_model = str(cfg.get("model_paths", "1")) not in ("0", "false", "no")
        self.model_paths = (self.inv.get("paths") or {}) if use_model else {}
        self.logger.info("dtcg: routing along %s", "the model's paths from the inventory (%d switches)"
                         % len(self.model_paths) if self.model_paths else
                         "shortest paths, first switch in name order")
        # position of each switch in name order: offset of its turn when flow statistics are
        # polled every k-th tick (DTCG_FLOW_POLL_EVERY)
        self.sw_index = {int(self.inv["switches"][s]["dpid"]): i
                         for i, s in enumerate(sorted(self.inv["switches"], key=lambda n: (len(n), n)))}

        # per-datapath state
        self.dps = {}
        self.configured = set()                                   # dpids configured since the app started
        self.reconnects = defaultdict(int)
        self.pin = defaultdict(int)
        self.pin_bytes = defaultdict(int)
        self.fm = defaultdict(int)
        self.fm_bytes = defaultdict(int)
        self.fm_errors = defaultdict(int)
        self.table_full_until = defaultdict(float)
        self.misses = defaultdict(lambda: defaultdict(int))     # dpid -> (src, dst) -> packets
        self.echo_rtt = {}                                        # dpid -> (t, rtt_ms)
        self.link_delay = {}                                      # (src, dst) names -> (t, ms)
        self.qdisc = {}                                           # (switch, port) -> (backlog_pkts, drops)
        self.last_flows = {}                                      # dpid -> list of OFPFlowStats
        self.reactive_counter = 0
        self.meter_ids = defaultdict(lambda: 1)
        # ASSUMPTION: a flow whose rules were installed less than DTCG_DEDUP_MS ago is not installed again
        self.dedup_s = float(cfg.get("dedup_ms", 500)) / 1000.0
        self.recent_installs = {}
        self.dedup_hits = 0

        # policy versions: version -> {"rules": [...], "status": ...}; approved signatures by cookie
        self.version = 0
        self.versions = {0: {"rules": [], "status": "installed", "t": time.time()}}
        self.cookie_sig = {}        # cookie -> signature as reported by the switch (approved rules)
        self.pending_cookies = {}   # cookie -> switch name, waiting for the first stats reply
        self.baseline = defaultdict(list)   # switch -> [(table, priority, match kwargs, inst spec, cookie)]
        self.policy_meters = defaultdict(list)  # version -> [(dpid, meter_id)]
        self.foreign_sigs = set()   # LLDP trap rule of ryu.topology (approved, not ours)
        self._digest_sent = None

        # telemetry rounds
        self.rounds = {}
        self.xid_round = {}
        # Backpressure: at most one outstanding request of each kind per switch. A slow switch or
        # a busy controller otherwise queues a new request every tick and the OpenFlow channel
        # falls further and further behind (replies seconds late, all of them past the deadline).
        self.pending_req = {}     # (dpid, kind) -> t_sent of the outstanding request
        self.echo_pending = {}    # dpid -> t_sent of the outstanding echo
        self.partial = {}         # (dpid, xid) -> bodies of a multipart reply collected so far
        self.carry = {}           # (dpid, kind) -> (t_sent, bodies): reply that missed its round
        self.req_timeout_s = float(cfg.get("request_timeout_s", 2.0))
        self.stats_counts = defaultdict(int)   # diagnostics: sent / skipped / late / on_time per kind
        self.seq = 0
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.proc = psutil.Process(os.getpid()) if psutil else None
        if self.proc is not None:
            self.proc.cpu_percent(None)

        wsgi = kwargs["wsgi"]
        wsgi.register(DtcgRest, {"dtcg_app": self})
        if self.gc_tuned:
            # as the collector does (dt_catgard.collector.service.collector_gc): with the default
            # thresholds a flow table of thousands of rules meant full collections of up to 100 ms
            # every few seconds, which found nothing to free and stalled polling and Packet-Ins
            gc.collect()
            gc.freeze()
            gc.set_threshold(*GC_THRESHOLDS)
        self.logger.info("dtcg: flow tables %s, wire %s, gc %s", "as OpenFlow entries" if self.flow_wire_binary
                         else "as JSON rows (cache %s)" % ("on" if self.flow_cache_used else "off"),
                         "zlib" if self.wire_compress else "uncompressed",
                         "thresholds %s, start frozen" % (GC_THRESHOLDS,) if self.gc_tuned else "default")
        hub.spawn(self._poll_loop)
        if self.probe_s > 0:
            hub.spawn(self._probe_loop)
        if self.use_qdisc:
            hub.spawn(self._qdisc_loop)
        self.logger.info("dtcg: inventory %s (%d switches, %d hosts), collector %s:%d, tick %.0f ms, "
                         "flow-table cache %s", self.inv.get("topology"), len(self.sw_dpid), len(self.hosts),
                         self.collector[0], self.collector[1], self.poll_s * 1000,
                         "on (check every %d)" % self.flow_check_every if self.flow_cache_used else "off")

    # ================================================================ helpers
    def name_of(self, dpid):
        return self.sw_name.get(dpid, "s%d" % dpid)

    def send_flow_mod(self, dp, mod):
        dp.send_msg(mod)              # serialises the message (mod.buf is set afterwards)
        self.fm[dp.id] += 1
        self.fm_bytes[dp.id] += len(mod.buf) if getattr(mod, "buf", None) else 0

    @staticmethod
    def _next_xid(dp):
        """Next transaction id of the datapath (what Datapath.set_xid would assign)."""
        dp.xid = (dp.xid + 1) & dp.ofproto.MAX_XID
        return dp.xid

    def send_raw_flow_mod(self, dp, buf):
        """A Flow-Mod already encoded by dtcg_fastof (same bytes as Ryu's OFPFlowMod)."""
        dp.send(buf)
        self.fm[dp.id] += 1
        self.fm_bytes[dp.id] += len(buf)

    def add_flow(self, dp, table, priority, match, inst, cookie, idle=0, hard=0):
        parser, ofp = dp.ofproto_parser, dp.ofproto
        mod = parser.OFPFlowMod(datapath=dp, cookie=cookie, cookie_mask=0, table_id=table,
                                command=ofp.OFPFC_ADD, idle_timeout=int(idle), hard_timeout=int(hard),
                                priority=int(priority), buffer_id=ofp.OFP_NO_BUFFER, out_port=ofp.OFPP_ANY,
                                out_group=ofp.OFPG_ANY, flags=0, match=match, instructions=inst)
        self.send_flow_mod(dp, mod)

    def _inst(self, dp, spec):
        """Instructions from a spec: ("goto", table) | ("output", port) | ("controller",) |
        ("drop",) | ("meter", meter_id, then) where then is a spec."""
        parser, ofp = dp.ofproto_parser, dp.ofproto
        kind = spec[0]
        if kind == "goto":
            return [parser.OFPInstructionGotoTable(spec[1])]
        if kind == "output":
            return [parser.OFPInstructionActions(ofp.OFPIT_APPLY_ACTIONS, [parser.OFPActionOutput(spec[1])])]
        if kind == "controller":
            return [parser.OFPInstructionActions(ofp.OFPIT_APPLY_ACTIONS, [
                parser.OFPActionOutput(ofp.OFPP_CONTROLLER, ofp.OFPCML_NO_BUFFER)])]
        if kind == "drop":
            return []
        if kind == "meter":
            return [parser.OFPInstructionMeter(spec[1], ofp.OFPIT_METER)] + self._inst(dp, spec[2])
        raise ValueError("unknown instruction spec %r" % (spec,))

    @staticmethod
    def match_dict(match):
        """OFPMatch -> {field: value}; masked values as (value, mask)."""
        try:
            return {k: v for k, v in match.items()}
        except AttributeError:  # fall back to the JSON form of the match
            out = {}
            for f in match.to_jsondict()["OFPMatch"]["oxm_fields"]:
                tlv = f["OXMTlv"]
                out[tlv["field"]] = tlv["value"] if tlv.get("mask") is None else (tlv["value"], tlv["mask"])
            return out

    def actions_of(self, dp, instructions):
        """Canonical action strings and numeric output ports of a flow's instructions."""
        ofp = dp.ofproto
        acts, ports = [], []
        for inst in instructions:
            if hasattr(inst, "actions"):
                for a in inst.actions:
                    if hasattr(a, "port"):
                        p = a.port
                        if p == ofp.OFPP_CONTROLLER:
                            acts.append("output:controller")
                        elif p == ofp.OFPP_IN_PORT:
                            acts.append("output:in_port")
                        elif p == ofp.OFPP_FLOOD or p == ofp.OFPP_ALL:
                            acts.append("output:flood")
                        elif p == ofp.OFPP_NORMAL:
                            acts.append("output:normal")
                        else:
                            acts.append("output:%d" % p)
                            ports.append(int(p))
                    else:
                        acts.append(type(a).__name__.replace("OFPAction", "").lower())
            elif hasattr(inst, "table_id"):
                acts.append("goto:%d" % inst.table_id)
            elif hasattr(inst, "meter_id"):
                acts.append("meter:%d" % inst.meter_id)
        return acts, ports

    # ======================================================== switch lifecycle
    @set_ev_cls(ofp_event.EventOFPSwitchFeatures, CONFIG_DISPATCHER)
    def switch_features(self, ev):
        dp = ev.msg.datapath
        name = self.name_of(dp.id)
        parser, ofp = dp.ofproto_parser, dp.ofproto
        if dp.id not in self.configured:
            # first connection since the app started: start from a clean switch, i.e. remove
            # every flow and meter left by a previous run
            self.send_flow_mod(dp, parser.OFPFlowMod(datapath=dp, table_id=ofp.OFPTT_ALL, command=ofp.OFPFC_DELETE,
                                                     out_port=ofp.OFPP_ANY, out_group=ofp.OFPG_ANY,
                                                     match=parser.OFPMatch()))
            dp.send_msg(parser.OFPMeterMod(datapath=dp, command=ofp.OFPMC_DELETE, flags=0, meter_id=ofp.OFPM_ALL))
        else:
            # ASSUMPTION: a reconnection (the switch dropped the connection, e.g. to a controller
            # that did not answer in time) keeps the flow table: with fail_mode=secure the switch
            # kept forwarding by its rules meanwhile, and wiping them would turn every active flow
            # into Packet-Ins at once. The baseline rules below are added again (an identical add
            # replaces a rule and keeps its counters).
            self.reconnects[dp.id] += 1
            self.logger.warning("dtcg: switch %s reconnected (%d since start); flow table kept",
                                name, self.reconnects[dp.id])
        self.configured.add(dp.id)
        rules = [
            (TABLE_POLICY, PRIO_TABLE_MISS, {}, ("goto", TABLE_FWD)),
            (TABLE_POLICY, PRIO_IPV6_DROP, {"eth_type": ETH_IPV6}, ("drop",)),
            (TABLE_FWD, PRIO_TABLE_MISS, {}, ("controller",)),
        ]
        # ASSUMPTION: approved segmentation -- protected host:port reachable only from the
        # listed hosts; the ACL sits at the protected host's switch (table 0)
        for prot in self.inv.get("protected", []):
            srv = self.hosts.get(prot["host"])
            if srv is None or srv["switch"] != name:
                continue
            base = {"eth_type": ETH_IPV4, "ip_proto": 6, "ipv4_dst": srv["ip"], "tcp_dst": int(prot["tcp_dst"])}
            rules.append((TABLE_POLICY, PRIO_ACL, dict(base), ("drop",)))
            for h in prot.get("allow_from", []):
                if h in self.hosts:
                    m = dict(base)
                    m["ipv4_src"] = self.hosts[h]["ip"]
                    rules.append((TABLE_POLICY, PRIO_ACL_ALLOW, m, ("goto", TABLE_FWD)))
        self.baseline[name] = []
        for i, (table, prio, m, spec) in enumerate(rules):
            cookie = C.make_cookie(C.KIND_BASELINE, (dp.id << 16) | i)
            self.baseline[name].append((table, prio, m, spec, cookie))
            self.add_flow(dp, table, prio, parser.OFPMatch(**m), self._inst(dp, spec), cookie)
            self.pending_cookies[cookie] = name
        self.logger.info("dtcg: switch %s (dpid %d) configured with %d baseline rules", name, dp.id, len(rules))

    @set_ev_cls(ofp_event.EventOFPStateChange, [MAIN_DISPATCHER, DEAD_DISPATCHER])
    def state_change(self, ev):
        dp = ev.datapath
        if dp.id is None:
            return
        if ev.state == MAIN_DISPATCHER:
            self.dps[dp.id] = dp
        elif ev.state == DEAD_DISPATCHER:
            # when a switch reconnects, Ryu (ryu.topology) registers the new connection and only
            # then closes the old one: the close of the old connection must not unregister the
            # switch, or it would never be polled again
            if self.dps.get(dp.id) is dp:
                self.dps.pop(dp.id, None)
                self.logger.warning("dtcg: switch %s disconnected", self.name_of(dp.id))
            else:
                self.logger.warning("dtcg: switch %s: old connection closed, new one kept", self.name_of(dp.id))

    @set_ev_cls(topo_event.EventLinkAdd)
    def link_add(self, ev):
        s, d = ev.link.src, ev.link.dst
        self.lldp_links.add((self.name_of(s.dpid), int(s.port_no), self.name_of(d.dpid), int(d.port_no)))

    @set_ev_cls(topo_event.EventLinkDelete)
    def link_delete(self, ev):
        s, d = ev.link.src, ev.link.dst
        self.lldp_links.discard((self.name_of(s.dpid), int(s.port_no), self.name_of(d.dpid), int(d.port_no)))

    @set_ev_cls(ofp_event.EventOFPErrorMsg, [HANDSHAKE_DISPATCHER, CONFIG_DISPATCHER, MAIN_DISPATCHER])
    def error_msg(self, ev):
        msg = ev.msg
        ofp = msg.datapath.ofproto
        if msg.type == ofp.OFPET_FLOW_MOD_FAILED:
            self.fm_errors[msg.datapath.id] += 1
            if msg.code == ofp.OFPFMFC_TABLE_FULL:
                self.table_full_until[msg.datapath.id] = time.time() + 1.0
                return
        self.logger.debug("dtcg: OpenFlow error type=%s code=%s from %s", msg.type, msg.code,
                          self.name_of(msg.datapath.id))

    # ============================================================== packet-in
    @set_ev_cls(ofp_event.EventOFPPacketIn, MAIN_DISPATCHER)
    def packet_in(self, ev):
        msg = ev.msg
        dp = msg.datapath
        t = time.time()
        self.pin[dp.id] += 1
        # OpenFlow bytes of the Packet-In message (msg.buf = received message; fallback: frame)
        self.pin_bytes[dp.id] += len(msg.buf) if getattr(msg, "buf", None) else len(msg.data or b"")
        data = msg.data
        if len(data) < 14:
            return
        ethertype = struct.unpack("!H", data[12:14])[0]
        in_port = msg.match["in_port"]
        if ethertype == ETH_LLDP or ethertype == ETH_IPV6:
            return
        if ethertype == ETH_PROBE:
            self._probe_in(dp, in_port, data, t)
            return
        if ethertype == ETH_IPV4:
            five = F.ipv4_five_tuple(data) if FAST_PARSER else self._five_ryu(data)
            if five is not None:
                self._ipv4_in(dp, in_port, five, data)
            return
        if ethertype == ETH_ARP:
            a = packet.Packet(data).get_protocol(arp.arp)
            if a is not None:
                self._arp_in(dp, in_port, a, t)

    @staticmethod
    def _five_ryu(data):
        """(src, dst, proto, sport, dport) with ryu.lib.packet (DTCG_FAST_PARSER=0)."""
        pkt = packet.Packet(data)
        ip = pkt.get_protocol(ipv4.ipv4)
        if ip is None:
            return None
        sport = dport = None
        if ip.proto in (6, 17) and len(pkt.protocols) > 2:
            l4 = pkt.protocols[2]
            sport, dport = getattr(l4, "src_port", None), getattr(l4, "dst_port", None)
        return ip.src, ip.dst, ip.proto, sport, dport

    def _arp_in(self, dp, in_port, a, t):
        if a.opcode == arp.ARP_REPLY and a.dst_ip == ARP_PROBE_IP:
            # host-link delay probe: (round trip - echo of the switch) / 2
            h = self.ip_host.get(a.src_ip)
            sent = getattr(self, "_arp_probe_sent", {}).pop(h, None)
            if h is not None and sent is not None:
                sw = self.hosts[h]["switch"]
                rtt = self.echo_rtt.get(dp.id, (0, 0.0))[1]
                d = max(0.0, ((t - sent) * 1000.0 - rtt) / 2.0)
                self.link_delay[(h, sw)] = (t, d)
                self.link_delay[(sw, h)] = (t, d)
            return
        if a.opcode != arp.ARP_REQUEST:
            return
        target = self.ip_host.get(a.dst_ip)
        if target is None:
            return
        # proxy ARP from the inventory
        mac = self.hosts[target]["mac"]
        p = packet.Packet()
        p.add_protocol(ethernet.ethernet(ethertype=ETH_ARP, dst=a.src_mac, src=mac))
        p.add_protocol(arp.arp(opcode=arp.ARP_REPLY, src_mac=mac, src_ip=a.dst_ip, dst_mac=a.src_mac, dst_ip=a.src_ip))
        p.serialize()
        self._packet_out(dp, dp.ofproto.OFPP_CONTROLLER, in_port, p.data)

    def _packet_out(self, dp, in_port, out_port, data):
        if FAST_PARSER:
            dp.send(F.packet_out(self._next_xid(dp), in_port, out_port, data))
            return
        parser, ofp = dp.ofproto_parser, dp.ofproto
        dp.send_msg(parser.OFPPacketOut(datapath=dp, buffer_id=ofp.OFP_NO_BUFFER, in_port=in_port,
                                        actions=[parser.OFPActionOutput(out_port)], data=data))

    def _graph(self):
        """switch -> neighbour switch -> out_port (cached until the link set changes)."""
        links = self.inv_links | self.lldp_links
        if self._adj_cache is None or self._adj_links != links:
            adj = defaultdict(dict)
            for (a, pa, b, pb) in links:
                adj[a][b] = pa
            self._adj_cache, self._adj_links, self._path_cache = adj, links, {}
        return self._adj_cache

    def _switch_path(self, src_sw, dst_sw):
        if src_sw == dst_sw:
            return [src_sw]
        adj = self._graph()
        key = (src_sw, dst_sw)
        if key in self._path_cache:
            return self._path_cache[key]
        path = None
        mp = self.model_paths.get(src_sw, {}).get(dst_sw)
        if mp and mp[0] == src_sw and mp[-1] == dst_sw and all(b in adj[a] for a, b in zip(mp[:-1], mp[1:])):
            path = list(mp)          # the model's path (inventory), while all its links are up
        prev = {src_sw: None}
        q = deque([src_sw] if path is None else [])
        while q and path is None:
            u = q.popleft()
            for v in sorted(adj[u], key=lambda n: (len(n), n)):
                if v not in prev:
                    prev[v] = u
                    if v == dst_sw:
                        path = [v]
                        while prev[path[-1]] is not None:
                            path.append(prev[path[-1]])
                        path = path[::-1]
                        break
                    q.append(v)
        self._path_cache[key] = path
        return path

    def _ipv4_in(self, dp, in_port, five, data):
        src, dst, proto, sport, dport = five
        name = self.name_of(dp.id)
        dst_host = self.ip_host.get(dst)
        if proto in (6, 17) and sport is not None and dport is not None:
            proto_fields = _ip_proto_fields(proto, sport, dport)
        else:
            proto_fields = {}
        path = None
        if dst_host is not None:
            path = self._switch_path(name, self.hosts[dst_host]["switch"])
        if path is None:
            # unknown destination: no rule can be installed -> counted as a table miss
            self.misses[dp.id][(src, dst)] += 1
            return
        if time.time() < self.table_full_until[dp.id]:
            # ASSUMPTION: while the switch reported a full table, the rule below will be refused,
            # so the packet is counted as a table miss as well
            self.misses[dp.id][(src, dst)] += 1
        adj = self._graph()
        hops = []
        for i, sw in enumerate(path):
            p_in = in_port if i == 0 else adj[sw].get(path[i - 1])
            p_out = self.hosts[dst_host]["port"] if i == len(path) - 1 else adj[sw].get(path[i + 1])
            if p_in is None or p_out is None:
                self.misses[dp.id][(src, dst)] += 1
                return
            hops.append((sw, p_in, p_out))
        # Packets of a flow whose rules were installed a moment ago (along the whole path) are only
        # forwarded: they reached the controller before the rules were in place -- at the ingress
        # switch, or at a downstream switch that the first packet reached before its Flow-Mod.
        # Installing the rules again for every such packet multiplies Flow-Mods exactly when the
        # controller is busy and makes it slower still.
        key = (src, dst, proto, sport, dport)
        now = time.time()
        t_prev = self.recent_installs.get(key)
        if t_prev is not None and now - t_prev < self.dedup_s:
            self.dedup_hits += 1
            self._packet_out(dp, in_port, hops[0][2], data)
            return
        self.recent_installs[key] = now
        if len(self.recent_installs) > 100000:
            self.recent_installs = {k: v for k, v in self.recent_installs.items() if now - v < self.dedup_s}
        self.reactive_counter += 1
        # install from the egress switch back to the ingress switch, then forward the first packet
        for i in range(len(hops) - 1, -1, -1):
            sw, p_in, p_out = hops[i]
            sdp = self.dps.get(self.sw_dpid.get(sw))
            if sdp is None:
                continue
            cookie = C.reactive_cookie(self.reactive_counter, ingress=(i == 0))
            if FAST_PARSER:
                ports = (sport, dport) if proto_fields else (None, None)
                self.send_raw_flow_mod(sdp, F.flow_mod_add(
                    self._next_xid(sdp), cookie, TABLE_FWD, PRIO_REACTIVE,
                    F.ipv4_match(p_in, src, dst, proto, *ports), F.apply_output(p_out),
                    idle_timeout=self.idle_timeout))
                continue
            parser = sdp.ofproto_parser
            m = dict(in_port=p_in, eth_type=ETH_IPV4, ipv4_src=src, ipv4_dst=dst, ip_proto=proto)
            m.update(proto_fields)
            self.add_flow(sdp, TABLE_FWD, PRIO_REACTIVE, parser.OFPMatch(**m), self._inst(sdp, ("output", p_out)),
                          cookie, idle=self.idle_timeout)
        self._packet_out(dp, in_port, hops[0][2], data)

    # ================================================================ probes
    def _probe_loop(self):
        while True:
            hub.sleep(self.probe_s)
            try:
                for (a, pa, b, pb) in sorted(self.inv_links | self.lldp_links):
                    dp = self.dps.get(self.sw_dpid.get(a))
                    if dp is None:
                        continue
                    payload = json.dumps({"s": a, "p": pa, "t": time.time()}).encode()
                    frame = (bytes.fromhex(PROBE_DST_MAC.replace(":", "")) + bytes.fromhex(PROBE_SRC_MAC.replace(":", ""))
                             + struct.pack("!H", ETH_PROBE) + payload)
                    self._packet_out(dp, dp.ofproto.OFPP_CONTROLLER, pa, frame)
                sent = {}
                for h, info in self.hosts.items():
                    dp = self.dps.get(self.sw_dpid.get(info["switch"]))
                    if dp is None:
                        continue
                    p = packet.Packet()
                    p.add_protocol(ethernet.ethernet(ethertype=ETH_ARP, dst=info["mac"], src=ARP_PROBE_MAC))
                    p.add_protocol(arp.arp(opcode=arp.ARP_REQUEST, src_mac=ARP_PROBE_MAC, src_ip=ARP_PROBE_IP,
                                           dst_mac="00:00:00:00:00:00", dst_ip=info["ip"]))
                    p.serialize()
                    sent[h] = time.time()
                    self._packet_out(dp, dp.ofproto.OFPP_CONTROLLER, info["port"], p.data)
                self._arp_probe_sent = sent
            except Exception as exc:  # keep probing whatever happens
                self.logger.warning("dtcg: probe loop: %s", exc)

    def _probe_in(self, dp, in_port, data, t):
        try:
            info = json.loads(data[14:].decode())
        except ValueError:
            return
        src, dst = info.get("s"), self.name_of(dp.id)
        src_dp = self.sw_dpid.get(src)
        rtt_a = self.echo_rtt.get(src_dp, (0, 0.0))[1]
        rtt_b = self.echo_rtt.get(dp.id, (0, 0.0))[1]
        # ASSUMPTION: one-way delay = probe time - half of both control round trips (clipped at 0)
        d = max(0.0, (t - float(info["t"])) * 1000.0 - rtt_a / 2.0 - rtt_b / 2.0)
        self.link_delay[(src, dst)] = (t, d)

    # ================================================================= qdisc
    _QDISC_DEV = re.compile(r"^qdisc \S+ \S+ dev (\S+) ")
    _QDISC_SENT = re.compile(r"Sent \d+ bytes \d+ pkt \(dropped (\d+)")
    _QDISC_BACKLOG = re.compile(r"backlog \S+ (\d+)p")
    _IFNAME = re.compile(r"^(s\d+)-eth(\d+)$")

    def parse_qdisc(self, text):
        out = {}
        dev = None
        for line in text.splitlines():
            m = self._QDISC_DEV.match(line)
            if m:
                dev = m.group(1)
                continue
            sm = self._IFNAME.match(dev or "")
            if not sm:
                continue
            key = (sm.group(1), int(sm.group(2)))
            q, d = out.get(key, (0, 0))
            m = self._QDISC_SENT.search(line)
            if m:
                d = max(d, int(m.group(1)))       # ASSUMPTION: max over the qdisc hierarchy of a device
            m = self._QDISC_BACKLOG.search(line)
            if m:
                q = max(q, int(m.group(1)))
            out[key] = (q, d)
        return out

    def _qdisc_loop(self):
        while True:
            try:
                res = subprocess.run(["tc", "-s", "qdisc", "show"], stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, timeout=1.0)
                self.qdisc = self.parse_qdisc(res.stdout.decode("utf-8", "replace"))
            except Exception as exc:
                self.logger.warning("dtcg: tc -s qdisc failed (%s); queue occupancy disabled", exc)
                self.qdisc = {}
                return
            hub.sleep(self.poll_s)

    # ============================================================= telemetry
    def _poll_loop(self):
        k = int(math.ceil(time.time() / self.poll_s))
        while True:
            target = k * self.poll_s
            delay = target - time.time()
            if delay > 0:
                hub.sleep(delay)
            now = time.time()
            if now - target > self.poll_s:          # overrun: skip the missed grid points
                k = int(math.floor(now / self.poll_s)) + 1
                continue
            try:
                self._start_round(k, now)
            except Exception as exc:
                self.logger.warning("dtcg: round %d failed to start: %s", k, exc)
            k += 1

    def _start_round(self, k, t_sent):
        r = _Round(k, t_sent)
        self.rounds[k] = r
        for old in [x for x in self.rounds if x < k - 20]:
            self.rounds.pop(old, None)
        for dpid, dp in list(self.dps.items()):
            parser, ofp = dp.ofproto_parser, dp.ofproto
            r.counters[dpid] = dict(packet_in=self.pin[dpid], packet_in_bytes=self.pin_bytes[dpid],
                                    flow_mod=self.fm[dpid], flow_mod_bytes=self.fm_bytes[dpid],
                                    flow_mod_errors=self.fm_errors[dpid])
            reqs = [("port", parser.OFPPortStatsRequest(dp, 0, ofp.OFPP_ANY)),
                    ("table", parser.OFPTableStatsRequest(dp, 0))]
            if (k + self.sw_index.get(dpid, 0)) % self.flow_every == 0:
                reqs.append(("flow", parser.OFPFlowStatsRequest(dp, 0, ofp.OFPTT_ALL, ofp.OFPP_ANY, ofp.OFPG_ANY,
                                                                0, 0, parser.OFPMatch())))
            for kind, req in reqs:
                t_pend = self.pending_req.get((dpid, kind))
                if t_pend is not None and t_sent - t_pend < self.req_timeout_s:
                    self.stats_counts[kind + "_skipped"] += 1     # previous request still unanswered
                    continue
                dp.set_xid(req)
                self.xid_round[(dpid, req.xid)] = (k, kind, t_sent)
                self.pending_req[(dpid, kind)] = t_sent
                r.expected.add((dpid, kind))
                dp.send_msg(req)
                self.stats_counts[kind + "_sent"] += 1
            t_echo = self.echo_pending.get(dpid)
            if t_echo is None or t_sent - t_echo >= self.req_timeout_s:
                self.echo_pending[dpid] = t_sent
                dp.send_msg(parser.OFPEchoRequest(dp, data=struct.pack("!dQ", time.time(), k)))
        if len(self.xid_round) > 100000:
            self.xid_round.clear()
        hub.spawn_after(self.deadline_s, self._finish_round, k)

    def _stats_reply(self, ev, kind):
        msg = ev.msg
        dp = msg.datapath
        key = self.xid_round.get((dp.id, msg.xid))
        if key is None:
            return
        k, _, t_req = key
        if kind == "flow" and FLOW_TEMPLATES is not None:
            self._flow_replies += 1
            if self._flow_replies % self.flow_check_every == 1:
                self._check_flow_parse(msg)
        self.partial.setdefault((dp.id, msg.xid), []).extend(msg.body)
        if msg.flags & dp.ofproto.OFPMPF_REPLY_MORE:
            return
        bodies = self.partial.pop((dp.id, msg.xid))
        self.xid_round.pop((dp.id, msg.xid), None)
        if kind == "flow":
            self.reply_ms[(dp.id, kind, t_req)] = (time.time() - t_req) * 1000.0
            if len(self.reply_ms) > 1000:
                self.reply_ms.clear()
        if self.pending_req.get((dp.id, kind)) == t_req:
            self.pending_req.pop((dp.id, kind), None)
        if kind == "flow":
            self.last_flows[dp.id] = bodies
        r = self.rounds.get(k)
        if r is not None and not r.done:
            r.got[(dp.id, kind)] = bodies
            r.expected.discard((dp.id, kind))
            self.stats_counts[kind + "_on_time"] += 1
            if not r.expected:
                self._finish_round(k)
        else:
            # missed its round: delivered with the next snapshot, with its own request time
            self.carry[(dp.id, kind)] = (t_req, bodies)
            self.stats_counts[kind + "_late"] += 1

    def _block(self, r, dpid, kind):
        """(bodies, request time) of a stats block for snapshot r: this round's reply, else a late
        reply of an earlier round (used once), else (None, None)."""
        if (dpid, kind) in r.got:
            self.carry.pop((dpid, kind), None)
            return r.got[(dpid, kind)], r.t_sent
        late = self.carry.pop((dpid, kind), None)
        if late is not None:
            return late[1], late[0]
        return None, None

    @set_ev_cls(ofp_event.EventOFPFlowStatsReply, MAIN_DISPATCHER)
    def flow_stats_reply(self, ev):
        self._stats_reply(ev, "flow")

    @set_ev_cls(ofp_event.EventOFPPortStatsReply, MAIN_DISPATCHER)
    def port_stats_reply(self, ev):
        self._stats_reply(ev, "port")

    @set_ev_cls(ofp_event.EventOFPTableStatsReply, MAIN_DISPATCHER)
    def table_stats_reply(self, ev):
        self._stats_reply(ev, "table")

    @set_ev_cls(ofp_event.EventOFPEchoReply, [HANDSHAKE_DISPATCHER, CONFIG_DISPATCHER, MAIN_DISPATCHER])
    def echo_reply(self, ev):
        data = ev.msg.data
        if data is None or len(data) != 16:
            return
        t0, _k = struct.unpack("!dQ", data)
        self.echo_rtt[ev.msg.datapath.id] = (time.time(), (time.time() - t0) * 1000.0)
        self.echo_pending.pop(ev.msg.datapath.id, None)

    def _flow_row(self, dp, st):
        """(row, match dict, actions) of a flow entry. The row is compact, in the field order of the
        collector's FlowStat (snapshot.py): match, priority, cookie, packet_count, byte_count,
        duration_sec, duration_nsec, idle_timeout, hard_timeout, table_id, actions, out_ports."""
        m = self.match_dict(st.match)
        acts, ports = self.actions_of(dp, st.instructions)
        row = [{k: (list(v) if isinstance(v, tuple) else v) for k, v in m.items()},
               st.priority, st.cookie, st.packet_count, st.byte_count, st.duration_sec,
               st.duration_nsec, st.idle_timeout, st.hard_timeout, st.table_id, acts, ports]
        return row, m, acts

    def _note_rule(self, name, st, m, acts):
        """Approved state: signature of a rule installed by this app, seen in a flow table for the
        first time; the LLDP trap of ryu.topology."""
        if st.cookie in self.pending_cookies:
            self.cookie_sig[st.cookie] = C.rule_signature(name, m, st.priority, acts)
            self.pending_cookies.pop(st.cookie, None)
        elif st.cookie == 0 and st.table_id == 0 and m.get("eth_type") == ETH_LLDP \
                and acts == ["output:controller"]:
            # ASSUMPTION: the LLDP trap that ryu.topology installs (table 0, priority 0xFFFF,
            # cookie 0) belongs to the approved state
            self.foreign_sigs.add(C.rule_signature(name, m, st.priority, acts))
            self.lldp_seen.add(name)

    @staticmethod
    def _raw_entries(data):
        """Flow-stats entries decoded from the bytes of a binary flow table (dtcg_fastof, else Ryu's
        parser), for the rare uses below."""
        out, off = [], 0
        while off < len(data):
            e = _FastFlowStatsBody.parser(data, off)
            out.append(e)
            off += e.length
        return out

    def _note_rules_raw(self, dp, name, data, pending_switches):
        """Notes of approved rules (as _flows_text makes them) from a flow table sent as OpenFlow bytes:
        its entries are decoded only when the bytes contain the cookie of a rule of this app that waits
        for its first appearance at this switch or, during its first 100 polls, until the LLDP trap of
        the switch was seen (a rule that never appears, e.g. refused by a full table, costs a byte
        search per poll, not a decode)."""
        pending = self.pending_cookies
        waiting = name in pending_switches and any(
            sw == name and struct.pack("!Q", c) in data for c, sw in pending.items())
        if not waiting:
            if name in self.lldp_seen or self.raw_note_polls[name] >= 100:
                return
            self.raw_note_polls[name] += 1
        for st in self._raw_entries(data):
            if st.cookie == 0 or st.cookie in pending:
                acts, _ = self.actions_of(dp, st.instructions)
                self._note_rule(name, st, self.match_dict(st.match), acts)

    def _flow_entries(self, dpid):
        """Entries of the last flow table of a switch (decoded now if it came as OpenFlow bytes)."""
        bodies = self.last_flows.get(dpid, [])
        if bodies and isinstance(bodies[0], RawFlowStats):
            return self._raw_entries(b"".join(b.data for b in bodies))
        return bodies

    _COOKIE_AT = struct.Struct("!H22xQ")      # length ... cookie of an ofp_flow_stats entry

    def _flow_cookies(self, dpid):
        """Cookies of the rules of the last flow table of a switch (no rule decoded)."""
        bodies = self.last_flows.get(dpid, [])
        if not (bodies and isinstance(bodies[0], RawFlowStats)):
            return [f.cookie for f in bodies]
        out = []
        unpack = self._COOKIE_AT.unpack_from
        for b in bodies:
            data, off = b.data, 0
            while off + 32 <= len(data):
                length, cookie = unpack(data, off)
                out.append(cookie)
                off += max(length, 48)
        return out

    def _flows_json(self, dp, name, stats):
        """Rows of a flow table (list for the snapshot JSON); notes approved rules on the way."""
        flows = []
        for st in stats:
            row, m, acts = self._flow_row(dp, st)
            self._note_rule(name, st, m, acts)
            flows.append(row)
        return flows

    def _flows_text(self, dp, name, stats):
        """JSON text of the rows of a flow table, the same as _dumps(self._flows_json(...)) (same
        notes as well): the static part of the row of a cached rule (dtcg_fastof FlowTemplate) is
        encoded once, at its first poll; later polls fill in duration and counters."""
        parts = []
        pending = self.pending_cookies
        for st in stats:
            tpl = getattr(st, "tpl", None)
            if tpl is None:
                row, m, acts = self._flow_row(dp, st)
                self._note_rule(name, st, m, acts)
                parts.append(_dumps(row))
                continue
            frag = tpl.frag
            if frag is None:
                row, _m, acts = self._flow_row(dp, st)
                frag = tpl.frag = ("[%s,%s,%s," % (_dumps(row[0]), _dumps(row[1]), _dumps(row[2])),
                                   ",%s,%s,%s,%s,%s]" % (_dumps(row[7]), _dumps(row[8]), _dumps(row[9]),
                                                         _dumps(row[10]), _dumps(row[11])),
                                   acts)
            c = st.cookie
            if c == 0 or c in pending:
                self._note_rule(name, st, self.match_dict(st.match), frag[2])
            parts.append("%s%d,%d,%d,%d%s" % (frag[0], st.packet_count, st.byte_count, st.duration_sec,
                                              st.duration_nsec, frag[1]))
        return "[" + ",".join(parts) + "]"

    def _check_flow_parse(self, msg):
        """Self-check of the cache: the entries of this flow-stats reply against a parse of the same
        bytes without the cache. Any difference switches the cache off for the rest of the run."""
        global FLOW_TEMPLATES
        self.flow_check["replies_checked"] += 1
        buf, off, n = msg.buf, ofproto_v1_3.OFP_MULTIPART_REPLY_SIZE, 0
        try:
            for st in msg.body:
                ref = F.parse_flow_stats(buf, off, None)
                off += st.length
                if ref is None or getattr(st, "tpl", None) is None:
                    continue
                n += 1
                for a in ("length", "table_id", "duration_sec", "duration_nsec", "priority", "idle_timeout",
                          "hard_timeout", "flags", "cookie", "packet_count", "byte_count", "match"):
                    if getattr(st, a) != getattr(ref, a):
                        raise ValueError("%s: %r != %r" % (a, getattr(st, a), getattr(ref, a)))
                if _inst_key(st.instructions) != _inst_key(ref.instructions):
                    raise ValueError("instructions differ")
        except Exception as exc:     # noqa: BLE001 - any difference ends the cache
            self.flow_check["mismatches"] += 1
            FLOW_TEMPLATES = None
            self.flow_text_ok = False
            self.logger.error("dtcg: flow-table cache: entry %d of a flow-stats reply differs from the "
                              "plain parse (%s); cache switched off", n, exc)
            # this reply from the bytes again, without the cache
            body, off = [], ofproto_v1_3.OFP_MULTIPART_REPLY_SIZE
            while off < msg.msg_len:
                e = _FastFlowStatsBody.parser(buf, off)
                body.append(e)
                off += e.length
            msg.body = body

    def approved_signatures(self):
        return sorted(set(self.cookie_sig.values()) | self.foreign_sigs)

    def required_signatures(self):
        """Approved rules that must be installed: this app's baseline rules (ACLs, table-miss, IPv6 drop)
        and the LLDP trap; the collector counts a missing one as divergence from the policy."""
        return sorted({sig for c, sig in self.cookie_sig.items() if C.cookie_kind(c) == C.KIND_BASELINE}
                      | self.foreign_sigs)

    def _finish_round(self, k):
        r = self.rounds.get(k)
        if r is None or r.done:
            return
        r.done = True
        now = time.time()
        switches = []
        flow_texts = []          # (placeholder in the JSON, rows as JSON text, datapath, entries)
        pending_switches = set(self.pending_cookies.values()) if self.flow_wire_binary else ()
        for name in sorted(self.sw_dpid, key=lambda n: (len(n), n)):
            dpid = self.sw_dpid[name]
            dp = self.dps.get(dpid)
            if dp is None or dpid not in r.counters:
                switches.append({"name": name, "dpid": dpid, "connected": False})
                continue
            c = r.counters[dpid]
            sw = {"name": name, "dpid": dpid, "connected": True,
                  "packet_in": c["packet_in"], "packet_in_bytes": c["packet_in_bytes"],
                  "flow_mod": c["flow_mod"], "flow_mod_bytes": c["flow_mod_bytes"],
                  "flow_mod_errors": c["flow_mod_errors"]}
            rtt = self.echo_rtt.get(dpid)
            sw["echo_rtt_ms"] = rtt[1] if rtt is not None and now - rtt[0] < 1.0 else None
            tables, t_tab = self._block(r, dpid, "table")
            if tables is not None:
                # ASSUMPTION: TCAM occupancy = active entries over all tables / configured flow limit
                sw["table"] = {"active_count": int(sum(t.active_count for t in tables)),
                               "max_entries": self.tcam_capacity}
                sw["table_t"] = t_tab
            ports, t_ports = self._block(r, dpid, "port")
            if ports is not None:
                sw["ports_t"] = t_ports
                plist = []
                for p in ports:
                    if p.port_no > 0xFFFFFF00:      # local / reserved ports
                        continue
                    q = self.qdisc.get((name, int(p.port_no)))
                    plist.append({"port_no": int(p.port_no), "rx_packets": p.rx_packets, "tx_packets": p.tx_packets,
                                  "rx_bytes": p.rx_bytes, "tx_bytes": p.tx_bytes, "rx_dropped": p.rx_dropped,
                                  "tx_dropped": p.tx_dropped, "rx_errors": p.rx_errors, "tx_errors": p.tx_errors,
                                  "queue_len": None if q is None else q[0],
                                  "qdisc_drops": None if q is None else q[1]})
                sw["ports"] = plist
            flows, t_flows = self._block(r, dpid, "flow")
            if flows is not None:
                if flows and isinstance(flows[0], RawFlowStats):
                    # the entries as the switch sent them; the collector decodes them (format 2)
                    data = b"".join(b.data for b in flows)
                    self._note_rules_raw(dp, name, data, pending_switches)
                    token = "\x00dtcg-flows-%d\x00" % dpid
                    flow_texts.append((_dumps(token), '"%s"' % base64.b64encode(data).decode("ascii"), dp, None))
                    sw["flows_of"] = token
                elif self.flow_wire_binary:
                    sw["flows_of"] = ""                   # empty table: no body element at all
                elif self.flow_text_ok:
                    # placeholder, replaced by the JSON text of the rows below (a NUL cannot occur
                    # in any other string of the snapshot)
                    token = "\x00dtcg-flows-%d\x00" % dpid
                    flow_texts.append((_dumps(token), self._flows_text(dp, name, flows), dp, flows))
                    sw["flows"] = token
                else:
                    sw["flows"] = self._flows_json(dp, name, flows)
                sw["flows_t"] = t_flows
                ms = self.reply_ms.pop((dpid, "flow", t_flows), None)
                if ms is not None:
                    # request -> last part of the reply as handled here: the switch's dump, the
                    # transfer and the app's own backlog (for the timing analysis of a run)
                    sw["flows_reply_ms"] = round(ms, 2)
                # table misses without a rule since the previous flow table of this switch: they go
                # with the flow table, whose packet counts cover the same interval (the collector
                # uses both only together, for the distribution features)
                pairs = sorted(self.misses.pop(dpid, {}).items(), key=lambda kv: -kv[1])
                sw["misses"] = [[a, b, n] for (a, b), n in pairs[:self.miss_top]]
                rest = pairs[self.miss_top:]
                sw["misses_tail"] = [len(rest), sum(n for _, n in rest)] if rest else None
            switches.append(sw)
        links = []
        for (a, pa, b, pb) in sorted(self.inv_links | self.lldp_links):
            if (a, pa, b, pb) not in self.lldp_links:
                continue                       # report what LLDP discovered
            d = self.link_delay.get((a, b))
            links.append({"src": a, "src_port": pa, "dst": b, "dst_port": pb,
                          "delay_ms": d[1] if d is not None and now - d[0] <= self.delay_max_age else None})
        for h, info in sorted(self.hosts.items()):
            for (a, pa, b, pb) in ((h, 0, info["switch"], info["port"]), (info["switch"], info["port"], h, 0)):
                d = self.link_delay.get((a, b))
                links.append({"src": a, "src_port": pa, "dst": b, "dst_port": pb,
                              "delay_ms": d[1] if d is not None and now - d[0] <= self.delay_max_age else None})
        approved = self.approved_signatures()
        digest = C.signatures_digest(approved)
        send_full = digest != self._digest_sent or self.seq % 50 == 0
        snap = {
            "format": C.SNAPSHOT_FORMAT_BIN if self.flow_wire_binary else C.SNAPSHOT_FORMAT,
            "seq": self.seq, "tick": k, "timestamp": r.t_sent,
            "interval_s": self.poll_s, "collected_at": now,
            "stats_counts": dict(self.stats_counts) if self.seq % 50 == 0 else None,
            "controller": {"name": self.inv.get("controller", "c0"),
                           # ASSUMPTION: process CPU in % of one core (psutil), memory in % of RAM
                           "cpu_percent": self.proc.cpu_percent(None) if self.proc else None,
                           "mem_percent": self.proc.memory_percent() if self.proc else None},
            "switches": switches,
            "links": links,
            "hosts": ([{"name": h, "mac": v["mac"], "ipv4": v["ip"], "switch": v["switch"], "port": v["port"]}
                       for h, v in sorted(self.hosts.items())] if self.seq % 50 == 0 else None),
            "policy": {"version": self.version, "digest": digest, "approved": approved if send_full else None,
                       "required": self.required_signatures() if send_full else None},
        }
        self._digest_sent = digest
        text = json.dumps(snap, separators=(",", ":"))
        if flow_texts:
            text = self._splice_flows(text, flow_texts)
        for d in C.encode_datagrams(text, self.seq, compress=self.wire_compress):
            try:
                self.sock.sendto(d, self.collector)
            except OSError as exc:
                self.logger.warning("dtcg: cannot send snapshot %d: %s", self.seq, exc)
                break
            for addr in self.mirrors:
                try:
                    self.sock.sendto(d, addr)
                except OSError:
                    pass
        self.seq += 1
        self.rounds.pop(k, None)
        if self.flow_cache_used and self.seq % 600 == 1:
            # once a minute: evidence in ryu.log that the cache was on and its checks agreed
            self.logger.info("dtcg: flow-table cache after %d snapshots: %s", self.seq,
                             json.dumps(self.flow_cache_state(), sort_keys=True))

    def _splice_flows(self, text, flow_texts):
        """Snapshot JSON with the placeholders of the flow tables replaced by their rows (in the
        order of the switches, i.e. of the placeholders). Every DTCG_FLOW_CHECK_EVERY-th snapshot
        the rows are also encoded the plain way and compared; at the first difference the plain
        rows are sent and the cache is switched off."""
        check = self.seq % self.flow_check_every == 0
        pieces, pos = [], 0
        for token_json, rows, dp, flows in flow_texts:
            if check and self.flow_text_ok and flows is not None:
                self.flow_check["snapshots_checked"] += 1
                plain = _dumps([self._flow_row(dp, st)[0] for st in flows])
                if plain != rows:
                    self.flow_check["mismatches"] += 1
                    self.flow_text_ok = False
                    self.logger.error("dtcg: flow-table cache: rows of %s differ from the plain encoding "
                                      "(snapshot %d); plain rows sent, cache switched off",
                                      self.name_of(dp.id), self.seq)
                    rows = plain
            j = text.index(token_json, pos)
            pieces.append(text[pos:j])
            pieces.append(rows)
            pos = j + len(token_json)
        pieces.append(text[pos:])
        return "".join(pieces)

    def flow_cache_state(self):
        if not self.flow_cache_used:
            return {"on": False}
        out = dict(FLOW_TEMPLATES.stats()) if FLOW_TEMPLATES is not None else {}
        out.update(self.flow_check, on=self.flow_text_ok)
        return out

    # ================================================================ policy
    def translate_match(self, name, match):
        """Response-module match (src/dst host names, proto name, dport, in_port neighbour) or raw
        OpenFlow fields -> list of OFPMatch kwargs (a dport without proto gives a TCP and a UDP rule)."""
        m = {}
        raw = dict(match or {})
        proto = raw.pop("proto", None)
        dport = raw.pop("dport", None)
        for key in ("src", "dst"):
            v = raw.pop(key, None)
            if v is None or v == "spoofed":     # ASSUMPTION: spoofed sources cannot be matched by address
                continue
            ip = self.hosts[v]["ip"] if v in self.hosts else v
            m["ipv4_src" if key == "src" else "ipv4_dst"] = ip
        if "in_port" in raw:
            v = raw.pop("in_port")
            m["in_port"] = self.nb_port[name][v] if isinstance(v, str) and v in self.nb_port.get(name, {}) else int(v)
        m.update(raw)                            # raw OpenFlow fields pass through
        protos = {"tcp": [6], "udp": [17], "icmp": [1], None: [6, 17] if dport is not None else [None]}
        # (not protos.get(proto, [int(proto)]): the default would be evaluated for "tcp" too)
        plist = protos[proto] if proto in protos else [int(proto)]
        out = []
        for p in plist:
            mm = dict(m)
            if p is not None:
                mm["ip_proto"] = p
            if dport is not None:
                mm["tcp_dst" if p == 6 else "udp_dst"] = int(dport)
            if any(k.startswith(("ipv4", "ip_", "tcp", "udp", "icmp")) for k in mm):
                mm["eth_type"] = ETH_IPV4
            out.append(mm)
        return out

    def install_policy(self, version, rules):
        # a version number freed by a rollback may be used again (the response engine numbers
        # versions current + 1)
        if version in self.versions and self.versions[version]["status"] != "rolled_back":
            raise ValueError("version %d already exists" % version)
        if version <= self.version:
            raise ValueError("version %d is not newer than the current version %d" % (version, self.version))
        # the version is recorded BEFORE any Flow-Mod is sent (rollback must always be possible)
        self.versions[version] = {"rules": list(rules), "status": "recorded", "t": time.time()}
        previous = self.version
        try:
            installed, restored = self._install_rules(version, rules)
        except (KeyError, ValueError, TypeError):
            # a rule that cannot be installed: what was sent of this version is removed again, so that the
            # switches keep the previous version and the number can be used again
            self.version = version
            self.rollback(previous)
            raise
        self.version = version
        self.versions[version]["status"] = "installed"
        return installed, restored

    def _install_rules(self, version, rules):
        installed = restored = 0
        index = 0
        for rule in rules:
            name = rule["switch"]
            dp = self.dps.get(self.sw_dpid.get(name))
            if dp is None:
                raise ValueError("switch %s is not connected" % name)
            action = rule["action"]
            if action == "restore_policy":
                restored += self.restore_policy(dp, name)
                continue
            parser, ofp = dp.ofproto_parser, dp.ofproto
            prio = int(rule.get("priority", 1000))
            table = TABLE_FWD if prio < PRIO_REACTIVE else TABLE_POLICY
            idle = int(math.ceil(float(rule.get("idle_timeout") or 0)))
            hard = int(math.ceil(float(rule.get("hard_timeout") or 0)))
            if action == "drop":
                spec = ("drop",)
            elif action == "allow":
                spec = ("goto", TABLE_FWD) if table == TABLE_POLICY else ("controller",)
            elif action == "meter":
                rate = rule.get("rate_limit_pps")
                if rate is None:
                    raise ValueError("meter rule without rate_limit_pps")
                mid = self.meter_ids[dp.id]
                self.meter_ids[dp.id] += 1
                pps = max(1, int(round(float(rate))))
                dp.send_msg(parser.OFPMeterMod(datapath=dp, command=ofp.OFPMC_ADD,
                                               flags=ofp.OFPMF_PKTPS | ofp.OFPMF_BURST, meter_id=mid,
                                               bands=[parser.OFPMeterBandDrop(
                                                   rate=pps, burst_size=max(1, int(round(pps * METER_BURST_S))))]))
                self.policy_meters[version].append((dp.id, mid))
                then = ("goto", TABLE_FWD) if table == TABLE_POLICY else ("controller",)
                spec = ("meter", mid, then)
            elif action == "redirect":
                # ASSUMPTION: "redirect" sends the traffic towards the inspection host instead of its destination
                insp = self.hosts[self.inspect_host]
                path = self._switch_path(name, insp["switch"])
                if not path:
                    raise ValueError("no path from %s to the inspection host" % name)
                port = insp["port"] if len(path) == 1 else self._graph()[name][path[1]]
                spec = ("output", port)
            else:
                raise ValueError("unknown action %r" % action)
            for m in self.translate_match(name, rule.get("match")):
                cookie = C.policy_cookie(version, index)
                index += 1
                self.add_flow(dp, table, prio, parser.OFPMatch(**m), self._inst(dp, spec), cookie, idle, hard)
                self.pending_cookies[cookie] = name
                installed += 1
        return installed, restored

    def restore_policy(self, dp, name):
        """Delete installed rules that are neither approved nor reactive; re-install missing baseline rules."""
        approved = set(self.approved_signatures())
        parser, ofp = dp.ofproto_parser, dp.ofproto
        removed = 0
        present = set()           # cookies of the rules that stay (approved or reactive)
        for st in self._flow_entries(dp.id):
            if C.cookie_kind(st.cookie) == C.KIND_REACTIVE:
                present.add(st.cookie)
                continue
            acts, _ = self.actions_of(dp, st.instructions)
            if C.rule_signature(name, self.match_dict(st.match), st.priority, acts) in approved:
                present.add(st.cookie)
                continue
            # an approved rule whose action was changed keeps its cookie: it is deleted here and put
            # back below with its approved action
            # dtcg_fastof entries carry the match as a dict (masked fields as (value, mask) tuples,
            # which OFPMatch accepts as they are); Ryu's own entries carry an OFPMatch
            match = st.match if hasattr(st.match, "serialize") else parser.OFPMatch(**st.match)
            self.send_flow_mod(dp, parser.OFPFlowMod(datapath=dp, table_id=st.table_id, command=ofp.OFPFC_DELETE_STRICT,
                                                     priority=st.priority, out_port=ofp.OFPP_ANY,
                                                     out_group=ofp.OFPG_ANY, match=match))
            removed += 1
        for table, prio, m, spec, cookie in self.baseline.get(name, []):
            if cookie not in present:
                self.add_flow(dp, table, prio, parser.OFPMatch(**m), self._inst(dp, spec), cookie)
                self.pending_cookies[cookie] = name
                removed += 1
        return removed

    def rollback(self, version):
        if version not in self.versions:
            raise ValueError("unknown version %d" % version)
        later = sorted(v for v in self.versions if v > version)
        mask = (0xFFFF << 48) | (0xFF << 40) | (0xFFFFFF << 16)
        for v in later:
            cookie = C.policy_cookie(v, 0)
            for dp in list(self.dps.values()):
                parser, ofp = dp.ofproto_parser, dp.ofproto
                self.send_flow_mod(dp, parser.OFPFlowMod(datapath=dp, cookie=cookie, cookie_mask=mask,
                                                         table_id=ofp.OFPTT_ALL, command=ofp.OFPFC_DELETE,
                                                         out_port=ofp.OFPP_ANY, out_group=ofp.OFPG_ANY,
                                                         match=parser.OFPMatch()))
            for dpid, mid in self.policy_meters.pop(v, []):
                dp = self.dps.get(dpid)
                if dp is not None:
                    dp.send_msg(dp.ofproto_parser.OFPMeterMod(datapath=dp, command=dp.ofproto.OFPMC_DELETE,
                                                              flags=0, meter_id=mid))
            for c in [c for c in self.cookie_sig if C.policy_version_of(c) == v]:
                self.cookie_sig.pop(c, None)
            for c in [c for c in self.pending_cookies if C.policy_version_of(c) == v]:
                self.pending_cookies.pop(c, None)
            self.versions[v]["status"] = "rolled_back"
        self.version = version
        return later

    def state(self):
        sw = {}
        for name, dpid in sorted(self.sw_dpid.items()):
            cookies = self._flow_cookies(dpid)
            sw[name] = {"dpid": dpid, "connected": dpid in self.dps, "rules": len(cookies),
                        "policy_rules": sum(1 for c in cookies if C.policy_version_of(c) is not None),
                        "reconnects": self.reconnects.get(dpid, 0)}
        return {"ok": True, "version": self.version,
                "versions": {str(v): d["status"] for v, d in sorted(self.versions.items())},
                "switches": sw,
                "links": sorted([list(l) for l in self.lldp_links]),
                "inventory": {"topology": self.inv.get("topology"), "switches": len(self.sw_dpid),
                              "hosts": len(self.hosts)},
                "snapshots_sent": self.seq,
                "stats_counts": dict(self.stats_counts),
                "flow_cache": self.flow_cache_state(),
                "flow_wire": "binary" if self.flow_wire_binary else "json",
                "reactive_installs": self.reactive_counter, "dedup_hits": self.dedup_hits}


class DtcgRest(ControllerBase):
    def __init__(self, req, link, data, **config):
        super(DtcgRest, self).__init__(req, link, data, **config)
        self.app = data["dtcg_app"]

    @staticmethod
    def _json(obj, status=200):
        return Response(status=status, content_type="application/json", charset="utf-8", text=json.dumps(obj))

    def _body(self, req):
        try:
            return json.loads(req.body.decode("utf-8") or "{}"), None
        except ValueError:
            return None, self._json({"ok": False, "error": "invalid JSON"}, 400)

    @route("dtcg", "/dtcg/policy", methods=["POST"])
    def post_policy(self, req, **kwargs):
        body, err = self._body(req)
        if err is not None:
            return err
        try:
            installed, restored = self.app.install_policy(int(body["version"]), list(body.get("rules", [])))
        except (KeyError, ValueError, TypeError) as exc:
            return self._json({"ok": False, "error": str(exc)}, 400)
        return self._json({"ok": True, "installed": installed, "restored": restored, "version": self.app.version})

    @route("dtcg", "/dtcg/rollback", methods=["POST"])
    def post_rollback(self, req, **kwargs):
        body, err = self._body(req)
        if err is not None:
            return err
        try:
            removed = self.app.rollback(int(body["version"]))
        except (KeyError, ValueError, TypeError) as exc:
            return self._json({"ok": False, "error": str(exc)}, 400)
        return self._json({"ok": True, "version": self.app.version, "removed_versions": removed})

    @route("dtcg", "/dtcg/state", methods=["GET"])
    def get_state(self, req, **kwargs):
        return self._json(self.app.state())
