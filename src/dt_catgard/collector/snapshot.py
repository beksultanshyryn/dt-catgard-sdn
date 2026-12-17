"""One raw statistics snapshot per tick, as sent by the Ryu application.

The Ryu application (stand/ryu_app/dtcg_ryu.py) polls OpenFlow flow / port /
table statistics on a 100 ms grid and sends one JSON document per tick. This
module defines that document (dataclasses, JSON round trip) and the helpers
that both sides must compute identically: cookie layout and rule signatures.
The Ryu application cannot import this package (it runs in a separate Python
3.9 venv), so it carries a copy of these helpers in stand/ryu_app/dtcg_common.py;
tests/test_collector_snapshot.py checks that the two copies agree.

JSON format ``dtcg-snapshot-1`` (null = not measured in this snapshot)::

    {"format": "dtcg-snapshot-1", "seq": 17, "tick": 17283746512,
     "timestamp": 1728374651.2003,      # time the stats requests were sent (PTP clock), s;
                                        # the snapshot describes the tick that ENDS at this time
     "interval_s": 0.1, "collected_at": 1728374651.2161,
     "controller": {"name": "c0", "cpu_percent": 12.5, "mem_percent": 3.1},
     "switches": [{"name": "s1", "dpid": 1, "connected": true,
                   "packet_in": 1200, "packet_in_bytes": 150000,     # cumulative, this switch
                   "flow_mod": 800, "flow_mod_bytes": 90000,         # cumulative, to this switch
                   "echo_rtt_ms": 0.41, "flows_reply_ms": 6.2,
                   "misses": [["10.0.0.1", "10.0.0.3", 1], ["10.0.0.1", "10.0.7.9", 1]],
                   "misses_tail": [880, 905],
                   "table": {"active_count": 37, "max_entries": 20000},
                   "ports": [{"port_no": 1, "rx_packets": 0, "tx_packets": 0, "rx_bytes": 0,
                              "tx_bytes": 0, "rx_dropped": 0, "tx_dropped": 0, "rx_errors": 0,
                              "tx_errors": 0, "queue_len": 0, "qdisc_drops": 0}],
                   "flows": [{"table_id": 1, "priority": 10, "cookie": 15548694787325149184,
                              "match": {"in_port": 1, "eth_type": 2048, "ipv4_src": "10.0.0.1",
                                        "ipv4_dst": "10.0.0.3", "ip_proto": 6,
                                        "tcp_src": 40001, "tcp_dst": 80},
                              "packet_count": 12, "byte_count": 3400,
                              "duration_sec": 3, "duration_nsec": 500000000,
                              "idle_timeout": 10, "hard_timeout": 0,
                              "actions": ["output:3"], "out_ports": [3]}]}],
     "links": [{"src": "s1", "src_port": 3, "dst": "s2", "dst_port": 3, "delay_ms": 1.1},
               {"src": "s2", "src_port": 3, "dst": "s1", "dst_port": 3, "delay_ms": 1.0},
               {"src": "h1", "src_port": 0, "dst": "s1", "dst_port": 1, "delay_ms": 0.6},
               {"src": "s1", "src_port": 1, "dst": "h1", "dst_port": 0, "delay_ms": 0.6}],
     "hosts": [{"name": "h1", "mac": "00:00:00:00:00:01", "ipv4": "10.0.0.1",
                "switch": "s1", "port": 1}],          # optional, sent now and then
     "policy": {"version": 3, "digest": "9f2c...", "approved": ["<signature>", ...],
                "required": ["<signature>", ...]}}

``links`` holds one entry per directed data link: switch links discovered by
LLDP (ryu.topology) and host links (host side has port 0). ``delay_ms`` is the
latest one-way delay estimate of that direction (switch links: probe frame sent
with Packet-Out and received as Packet-In, minus half of both echo round trips;
host links: half of an ARP round trip minus the switch echo, same value for both
directions); null = no measurement younger than DTCG_DELAY_MAX_AGE_S.
Counters (packet_in, flow_mod, port and flow counters) are cumulative.
``actions`` are canonical strings: "output:<port>", "output:controller",
"goto:<table>", "meter:<id>"; an empty list means drop. ``policy.approved`` may
be null when unchanged (the digest says which set is meant).

Format ``dtcg-snapshot-2`` (Ryu app with DTCG_FLOW_WIRE=binary, the default since
16.10.2026) is the same document except that a switch's flow table comes as
``"flows_of": "<base64>"``, the flow-stats entries as the switch sent them
(OpenFlow 1.3 ofp_flow_stats, the bodies of the multipart replies concatenated),
instead of ``flows``. ``SwitchStats.flows`` is then an ``OFTable``, decoded into
the same rows (ofbin.decode_rows) when it is first used; the collector does that
after the message of the tick is out. Decoding every rule into JSON rows took the
Ryu app about 1.8 us per rule on the critical path of the snapshot.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import zlib
from dataclasses import asdict, dataclass, field, fields
from typing import Any, Dict, Iterable, List, Optional, Sequence

try:                                    # optional (pip install orjson): about twice as fast on snapshots
    import orjson as _orjson
except ImportError:                     # pragma: no cover - depends on the environment
    _orjson = None
if os.environ.get("DTCG_JSON", "").strip().lower() == "json":
    _orjson = None

SNAPSHOT_FORMAT = "dtcg-snapshot-1"
SNAPSHOT_FORMAT_BIN = "dtcg-snapshot-2"          # flow tables as OpenFlow entries ("flows_of")
SNAPSHOT_FORMATS = (SNAPSHOT_FORMAT, SNAPSHOT_FORMAT_BIN)


def json_parser() -> str:
    """Which parser ``loads`` uses: "orjson" or "json"."""
    return "json" if _orjson is None else "orjson"


def loads(text: Any) -> Any:
    """json.loads of a snapshot document (or of a line of a raw recording). With the optional orjson
    package installed (and DTCG_JSON not set to "json") the document is parsed by orjson, which is
    about twice as fast on large flow tables and gives the same objects; a document it rejects (NaN
    or Infinity literals, lone surrogates) goes to json.loads. orjson would read an integer outside
    the 64-bit range as a float: no field of a snapshot can be one (OpenFlow counters and cookies are
    64-bit, tick and seq far smaller)."""
    if _orjson is not None:
        try:
            return _orjson.loads(text)
        except ValueError:
            pass
    if isinstance(text, (bytes, bytearray)):
        text = text.decode("utf-8")
    return json.loads(text)

# --------------------------------------------------------------- cookie layout
# ASSUMPTION: rules installed by the DT-CATGARD Ryu app carry a marker in the
# upper 16 bits of the cookie and a kind in the next 8 bits, so that reactive
# forwarding rules can be told apart from the policy (they are excluded from
# version_divergence) and baseline rules from the rest (excluded from rule_age).
COOKIE_MARK = 0xD7C6
KIND_BASELINE = 0x01   # table-miss, ARP, approved segmentation ACL (installed at switch connect)
KIND_REACTIVE = 0x02   # reactive forwarding rules (idle timeout)
KIND_POLICY = 0x03     # rules installed through POST /dtcg/policy (low bits: version, index)
_LOW_BITS = (1 << 40) - 1


def make_cookie(kind: int, low: int = 0) -> int:
    return (COOKIE_MARK << 48) | ((kind & 0xFF) << 40) | (low & _LOW_BITS)


def policy_cookie(version: int, index: int) -> int:
    """Cookie of rule ``index`` of policy ``version`` (version in bits 16..39)."""
    return make_cookie(KIND_POLICY, ((version & 0xFFFFFF) << 16) | (index & 0xFFFF))


def cookie_kind(cookie: int) -> Optional[int]:
    cookie = int(cookie)
    if (cookie >> 48) & 0xFFFF != COOKIE_MARK:
        return None
    return (cookie >> 40) & 0xFF


def reactive_cookie(counter: int, ingress: bool) -> int:
    """Cookie of a reactive forwarding rule. ``ingress`` marks the rule installed at the switch
    whose Packet-In triggered it: the first packet of the flow went to the controller and was
    sent on with a Packet-Out, so it is not in that rule's packet counter."""
    return make_cookie(KIND_REACTIVE, ((counter & 0xFFFFFFFF) << 1) | int(bool(ingress)))


def is_reactive(cookie: int) -> bool:
    return cookie_kind(cookie) == KIND_REACTIVE


def is_reactive_ingress(cookie: int) -> bool:
    return is_reactive(cookie) and bool(int(cookie) & 1)


def is_baseline(cookie: int) -> bool:
    return cookie_kind(cookie) == KIND_BASELINE


# ------------------------------------------------------------ rule signatures
def canonical_value(v: Any) -> Any:
    """Canonical JSON-friendly form of a match value (masked values -> "value/mask")."""
    if isinstance(v, (list, tuple)):
        if len(v) == 2:
            return f"{canonical_value(v[0])}/{canonical_value(v[1])}"
        return tuple(canonical_value(x) for x in v)
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, int):
        return v
    if isinstance(v, float):
        return int(v) if v.is_integer() else v
    if isinstance(v, str):
        s = v.strip().lower()
        return int(s) if s.isdigit() else s
    return v


def canonical_match(match: Dict[str, Any]) -> Dict[str, Any]:
    return {str(k): canonical_value(v) for k, v in sorted(match.items())}


def action_string(actions: Sequence[str]) -> str:
    return "+".join(str(a) for a in actions) if actions else "drop"


def rule_signature(switch: str, match: Dict[str, Any], priority: int, actions: Sequence[str]) -> str:
    """Signature (switch, match, priority, action) used to compare installed rules with the approved policy."""
    return json.dumps([switch, canonical_match(match), int(priority), action_string(actions)],
                      sort_keys=True, separators=(",", ":"))


def signatures_digest(signatures: Iterable[str]) -> str:
    h = hashlib.sha1()
    for s in sorted(signatures):
        h.update(s.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


# ------------------------------------------------------------ wire encoding
# A snapshot of a switch with thousands of rules does not fit into one UDP datagram,
# so the Ryu app sends it as JSON split into chunks:
#     b"DTCG" | u32 seq | u16 chunk index | u16 chunk count | payload (<= CHUNK_PAYLOAD bytes)
# (big endian). The concatenated payloads are zlib(JSON); with the magic b"DTCR" they are the
# JSON itself (DTCG_WIRE_COMPRESS: the Ryu app does not compress for a collector on the same
# machine, where zlib cost it about 1.2 us per rule and saved nothing). A plain JSON datagram
# (first byte "{") is accepted as well.
WIRE_MAGIC = b"DTCG"
WIRE_MAGIC_RAW = b"DTCR"
CHUNK_PAYLOAD = 60000
_HEADER_LEN = 12


def encode_datagrams(snapshot_json: str, seq: Optional[int] = None, chunk: int = CHUNK_PAYLOAD,
                     compress: bool = True) -> List[bytes]:
    """Split a snapshot JSON document into chunk datagrams (see the header layout above),
    zlib-compressed or (compress=False) as they are."""
    import struct
    if seq is None:
        seq = int(json.loads(snapshot_json)["seq"])
    data = snapshot_json.encode("utf-8")
    payload = zlib.compress(data, 1) if compress else data
    magic = WIRE_MAGIC if compress else WIRE_MAGIC_RAW
    parts = [payload[i:i + chunk] for i in range(0, len(payload), chunk)] or [b""]
    if len(parts) > 0xFFFF:
        raise ValueError("snapshot too large")
    seq = int(seq) & 0xFFFFFFFF
    return [magic + struct.pack(">IHH", seq, i, len(parts)) + p for i, p in enumerate(parts)]


class Reassembler:
    """Collects chunks of datagrams into complete snapshot JSON strings."""

    def __init__(self, max_pending: int = 64):
        self.max_pending = max_pending
        self.pending: Dict[int, Dict[int, bytes]] = {}
        self.counts: Dict[int, int] = {}
        self.order: List[int] = []
        self.incomplete_dropped = 0

    def feed(self, datagram: bytes) -> Optional[str]:
        import struct
        if datagram[:1] == b"{":
            return datagram.decode("utf-8")
        magic = datagram[:4]
        if (magic != WIRE_MAGIC and magic != WIRE_MAGIC_RAW) or len(datagram) < _HEADER_LEN:
            raise ValueError("not a DT-CATGARD datagram")
        seq, idx, n = struct.unpack(">IHH", datagram[4:_HEADER_LEN])
        if n == 0 or idx >= n:
            raise ValueError("bad chunk header")
        if seq not in self.pending:
            self.pending[seq] = {}
            self.counts[seq] = n
            self.order.append(seq)
            while len(self.order) > self.max_pending:
                old = self.order.pop(0)
                self.pending.pop(old, None)
                self.counts.pop(old, None)
                self.incomplete_dropped += 1
        self.pending[seq][idx] = datagram[_HEADER_LEN:]
        if len(self.pending[seq]) < self.counts[seq]:
            return None
        parts = self.pending.pop(seq)
        self.counts.pop(seq, None)
        self.order.remove(seq)
        payload = b"".join(parts[i] for i in range(n))
        if magic == WIRE_MAGIC_RAW:
            return payload.decode("utf-8")
        return zlib.decompress(payload).decode("utf-8")


# ----------------------------------------------------------------- dataclasses
_FIELD_NAMES: Dict[type, frozenset] = {}


def _from_dict(cls, d: Optional[Dict[str, Any]]):
    """Build a flat dataclass from a dict, ignoring unknown keys (forward compatibility)."""
    if d is None:
        return None
    names = _FIELD_NAMES.get(cls)
    if names is None:
        names = _FIELD_NAMES[cls] = frozenset(f.name for f in fields(cls))
    if names.issuperset(d):
        return cls(**d)
    return cls(**{k: v for k, v in d.items() if k in names})


@dataclass
class FlowStat:
    # The field order is also the order of a flow given as a JSON array ("compact row"), which
    # is how the Ryu app sends flow tables (smaller and faster to encode and parse than objects);
    # do not reorder. A flow given as a JSON object is read by field name.
    match: Dict[str, Any]
    priority: int = 0
    cookie: int = 0
    packet_count: int = 0
    byte_count: int = 0
    duration_sec: int = 0
    duration_nsec: int = 0
    idle_timeout: int = 0
    hard_timeout: int = 0
    table_id: int = 0
    actions: List[str] = field(default_factory=list)
    out_ports: List[int] = field(default_factory=list)

    @property
    def duration(self) -> float:
        return float(self.duration_sec) + float(self.duration_nsec) * 1e-9

    @property
    def is_table_miss(self) -> bool:
        return self.priority == 0 and not self.match

    @property
    def is_terminal(self) -> bool:
        """The rule decides the fate of the packet (forward / drop / to controller), no goto."""
        return not any(str(a).startswith("goto:") for a in self.actions)


_N_FLOW_FIELDS = 12


class FlowRows(list):
    """A flow table as compact rows: lists of the 12 FlowStat fields in field order, as the Ryu app
    sends them. ``Snapshot.from_dict(..., raw_flows=True)`` leaves flow tables in this form (what the
    collector service does: building FlowStat objects for thousands of rules per tick is a good part
    of the parsing time); FeatureCollector reads both forms."""
    __slots__ = ()


def flow_row(f: Any) -> list:
    """Compact row of a flow given as FlowStat, as a JSON object or as a (possibly shorter) row."""
    if type(f) is list and len(f) == _N_FLOW_FIELDS:
        return f
    if not isinstance(f, FlowStat):
        f = FlowStat(*f) if isinstance(f, list) else _from_dict(FlowStat, f)
    return [f.match, f.priority, f.cookie, f.packet_count, f.byte_count, f.duration_sec, f.duration_nsec,
            f.idle_timeout, f.hard_timeout, f.table_id, f.actions, f.out_ports]


class OFTable:
    """A flow table as the switch sent it (format dtcg-snapshot-2, "flows_of"): the OpenFlow
    flow-stats entries, base64-encoded. Decoded into FlowRows on first use (``rows``), with the
    static parts of the rules taken from ``prev`` (the decoder cache of the previous table of the
    same switch, see ofbin.decode_rows) when given; ``len`` counts the entries without decoding."""
    __slots__ = ("b64", "_rows", "cache")

    def __init__(self, b64: str):
        self.b64 = b64
        self._rows: Optional[FlowRows] = None
        self.cache: Optional[dict] = None       # decoder cache of this table (for the next one)

    def data(self) -> bytes:
        return base64.b64decode(self.b64)

    def rows(self, prev: Optional[dict] = None) -> "FlowRows":
        if self._rows is None:
            from .ofbin import decode_rows
            rows, self.cache = decode_rows(self.data(), prev)
            self._rows = FlowRows(rows)
        return self._rows

    def __len__(self) -> int:
        if self._rows is not None:
            return len(self._rows)
        from .ofbin import count_entries
        return count_entries(self.data())

    def __bool__(self) -> bool:
        return bool(self.b64)

    def __iter__(self):
        return iter(self.rows())

    def __eq__(self, other) -> bool:
        return isinstance(other, OFTable) and other.b64 == self.b64

    def __repr__(self) -> str:
        return "OFTable(%d bytes)" % (len(self.b64) * 3 // 4)


@dataclass
class PortStat:
    port_no: int
    rx_packets: int = 0
    tx_packets: int = 0
    rx_bytes: int = 0
    tx_bytes: int = 0
    rx_dropped: int = 0
    tx_dropped: int = 0
    rx_errors: int = 0
    tx_errors: int = 0
    queue_len: Optional[float] = None      # egress queue backlog, packets (tc qdisc); None = unknown
    qdisc_drops: Optional[int] = None      # cumulative qdisc drops; None = unknown


@dataclass
class TableStat:
    active_count: int
    max_entries: Optional[int] = None


@dataclass
class SwitchStats:
    name: str
    dpid: int
    connected: bool = True
    packet_in: Optional[int] = None
    packet_in_bytes: Optional[int] = None
    flow_mod: Optional[int] = None
    flow_mod_bytes: Optional[int] = None
    echo_rtt_ms: Optional[float] = None
    table: Optional[TableStat] = None
    ports: Optional[List[PortStat]] = None    # None = not received in this tick
    # None = not received in this tick; an OFTable for a table sent as OpenFlow entries ("flows_of")
    flows: Optional[List[FlowStat]] = None
    # IPv4 table misses at this switch for which the app installed NO rule here (unknown
    # destination, table full), as [src_ip, dst_ip, packets] for the most frequent pairs; the
    # remaining pairs are summarised in misses_tail = [n_pairs, n_packets] (null = nothing left
    # out). Misses that led to a rule are counted through that rule. They are reported together
    # with the flow table (flows), for the interval since the previous flow table of the switch.
    misses: Optional[List[List[Any]]] = None
    misses_tail: Optional[List[float]] = None
    # request times of the stats blocks (the Ryu app may deliver a reply that missed its own
    # tick with the next snapshot); None = the snapshot timestamp
    ports_t: Optional[float] = None
    flows_t: Optional[float] = None
    table_t: Optional[float] = None
    flow_mod_errors: Optional[int] = None     # cumulative OFPET_FLOW_MOD_FAILED errors (e.g. table full)
    # ms from the flow-stats request to the last part of its reply as the Ryu app handled it (the
    # switch's dump, the transfer, the app's backlog); with the flow table, since 16.10.2026
    flows_reply_ms: Optional[float] = None

    @classmethod
    def from_dict(cls, d: Dict[str, Any], raw_flows: bool = False) -> "SwitchStats":
        """raw_flows: keep the flow table as FlowRows (compact rows) instead of FlowStat objects."""
        d = dict(d)
        table = _from_dict(TableStat, d.pop("table", None))
        ports = d.pop("ports", None)
        flows = d.pop("flows", None)
        flows_of = d.pop("flows_of", None)
        sw = _from_dict(cls, d)
        sw.table = table
        sw.ports = None if ports is None else [_from_dict(PortStat, p) for p in ports]
        if flows_of is not None:
            t = OFTable(flows_of)
            sw.flows = t if raw_flows else [FlowStat(*f) for f in t.rows()]
        elif flows is None:
            sw.flows = None
        elif raw_flows:
            sw.flows = FlowRows([f if type(f) is list and len(f) == _N_FLOW_FIELDS else flow_row(f) for f in flows])
        else:
            sw.flows = [FlowStat(*f) if isinstance(f, list) else _from_dict(FlowStat, f) for f in flows]
        return sw


@dataclass
class ControllerStats:
    name: str = "c0"
    cpu_percent: Optional[float] = None
    mem_percent: Optional[float] = None


@dataclass
class LinkObs:
    src: str
    src_port: int
    dst: str
    dst_port: int
    delay_ms: Optional[float] = None


@dataclass
class HostObs:
    name: str
    mac: str
    ipv4: str
    switch: str
    port: int


@dataclass
class PolicyState:
    version: int = 0
    digest: Optional[str] = None
    approved: Optional[List[str]] = None
    # signatures that must be installed (the controller's baseline rules: ACLs, table-miss); sent with
    # the full approved set; None in recordings before 15.10.2026
    required: Optional[List[str]] = None


@dataclass
class Snapshot:
    seq: int
    tick: int
    timestamp: float
    interval_s: float = 0.1
    collected_at: Optional[float] = None
    controller: ControllerStats = field(default_factory=ControllerStats)
    switches: List[SwitchStats] = field(default_factory=list)
    links: Optional[List[LinkObs]] = None
    hosts: Optional[List[HostObs]] = None
    policy: Optional[PolicyState] = None
    format: str = SNAPSHOT_FORMAT

    # ------------------------------------------------------------ JSON
    def to_dict(self) -> Dict[str, Any]:
        tables = [(i, s.flows) for i, s in enumerate(self.switches) if isinstance(s.flows, OFTable)]
        if not tables:
            return asdict(self)
        # flow tables sent as OpenFlow entries stay that way ("flows_of")
        saved = [self.switches[i].flows for i, _ in tables]
        try:
            for i, _ in tables:
                self.switches[i].flows = None
            d = asdict(self)
        finally:
            for (i, _), t in zip(tables, saved):
                self.switches[i].flows = t
        for i, t in tables:
            del d["switches"][i]["flows"]
            d["switches"][i]["flows_of"] = t.b64
        return d

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), separators=(",", ":"), allow_nan=False)

    @classmethod
    def from_dict(cls, d: Dict[str, Any], raw_flows: bool = False) -> "Snapshot":
        """raw_flows: flow tables as FlowRows (compact rows) instead of FlowStat objects."""
        fmt = d.get("format", SNAPSHOT_FORMAT)
        if fmt not in SNAPSHOT_FORMATS:
            raise ValueError(f"unsupported snapshot format {fmt!r}")
        links = d.get("links")
        hosts = d.get("hosts")
        return cls(
            seq=int(d["seq"]),
            tick=int(d["tick"]),
            timestamp=float(d["timestamp"]),
            interval_s=float(d.get("interval_s", 0.1)),
            collected_at=d.get("collected_at"),
            controller=_from_dict(ControllerStats, d.get("controller")) or ControllerStats(),
            switches=[SwitchStats.from_dict(s, raw_flows) for s in d.get("switches", [])],
            links=None if links is None else [_from_dict(LinkObs, x) for x in links],
            hosts=None if hosts is None else [_from_dict(HostObs, x) for x in hosts],
            policy=_from_dict(PolicyState, d.get("policy")),
            format=fmt,
        )

    @classmethod
    def from_json(cls, text, raw_flows: bool = False) -> "Snapshot":
        return cls.from_dict(loads(text), raw_flows)

    def switch(self, name: str) -> Optional[SwitchStats]:
        for s in self.switches:
            if s.name == name:
                return s
        return None
