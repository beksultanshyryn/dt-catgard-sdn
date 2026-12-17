"""Reference: the collector's feature code as of commit 2ba6dcb, before the speed-up of October 2026
(src/dt_catgard/collector/features.py of that commit, only the imports made absolute). Kept unchanged
for tests/test_collector_equivalence.py, which checks that the current FeatureCollector gives the same
messages bit for bit. Not used by the package.

Original module docstring:
Raw features of table 2.2 from OpenFlow statistics snapshots.

``FeatureCollector.update(snapshot)`` turns one ``Snapshot`` (per-switch flow,
port and table statistics, controller counters, LLDP links, policy state) into
one ``TelemetryMessage``: node_values (N, 16) and edge_values (E, 9) in the
order of ``schema.NODE_FEATURES`` / ``schema.EDGE_FEATURES``. Values are raw
(un-normalised); NaN = not measured in this snapshot. Cells that do not apply
to a node / edge (e.g. CPU of a host) are left NaN: applicability masks are the
twin's job.

Counters become per-second rates from deltas against the previous snapshot of
the same switch, so the first snapshot gives NaN rates and NaN distribution /
flow features.

Deferred flow tables (``defer_flows=True``, what the collector service uses): the
flow tables of a snapshot are the expensive part (thousands of rules while a flow
table fills), so ``update`` leaves them out and the message of the tick goes out
at once; ``finish()``, called after the message is out, turns the queued tables
into flow features (policy, distribution and per-edge flow features), and the
next message carries them. Flow features thus lag one tick behind the counters;
the twin sees them as measured in that next tick. ASSUMPTION of this
implementation (the text does not say how telemetry is assembled within a tick).


Mapping of rules and ports to directed edges. The port -> neighbour map comes
from the deterministic port numbering of the stand (inventory.assign_ports),
refined by LLDP links and host reports in the snapshot. A rule at switch s with
in_port p and output port q describes traffic on (nb(p) -> s) and (s -> nb(q)).
To avoid counting a flow twice, every directed data edge u -> v is observed at
one switch only: at u when u is a switch (rules by output port, tx counters),
otherwise at v (host -> switch: rules by in_port, rx counters).
"""
from __future__ import annotations

import ipaddress
import json
import math
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from dt_catgard.config import GeneratorCfg
from dt_catgard.schema import EDGE_INDEX, N_EDGE_FEATURES, N_NODE_FEATURES, NODE_INDEX, SCHEMA_VERSION, EdgeType, Role
from dt_catgard.telemetry import TelemetryMessage
from dt_catgard.topology import Topology
from dt_catgard.collector.inventory import assign_ports, host_addresses
from dt_catgard.collector.snapshot import (KIND_BASELINE, KIND_REACTIVE, FlowStat, Snapshot, SwitchStats, action_string, canonical_match,
                       cookie_kind, is_baseline, is_reactive, is_reactive_ingress, rule_signature)

NI = NODE_INDEX
EI = EDGE_INDEX
ETH_IPV4 = 0x0800
TCP = 6
NAN = float("nan")

# OVS reports "no limit" as a huge max_entries; then the configured limit is used.
_NO_LIMIT = 1 << 31


class StaleSnapshot(ValueError):
    """A snapshot not newer than the last processed one (late or duplicate datagram).

    It would corrupt the counter history used for rates, and the twin rejects a message
    whose tick is not after the last accepted one anyway, so it is not turned into a message.
    """


# ===================================================================== helpers
def entropy_bits(counts: Sequence[float]) -> float:
    """Shannon entropy H = -sum p log2 p (bits) of non-negative counts; 0 when there are none."""
    c = np.asarray([x for x in counts if x > 0], dtype=float)
    total = c.sum()
    if total <= 0:
        return 0.0
    p = c / total
    return float(max(0.0, -(p * np.log2(p)).sum()))


def entropy_with_tail(counts: Sequence[float], tail: Optional[Sequence[float]] = None) -> float:
    """Entropy of explicit counts plus a tail of ``n_addr`` addresses that share ``n_pkts``
    packets evenly (the Ryu app reports only the most frequent table-miss addresses)."""
    c = [float(x) for x in counts if x > 0]
    n_addr = n_pkts = 0.0
    if tail and len(tail) == 2 and tail[0] > 0 and tail[1] > 0:
        n_addr, n_pkts = float(tail[0]), float(tail[1])
    total = sum(c) + n_pkts
    if total <= 0:
        return 0.0
    h = -sum((x / total) * math.log2(x / total) for x in c)
    if n_pkts > 0:
        p_each = n_pkts / n_addr / total
        h -= n_addr * p_each * math.log2(p_each)
    return max(0.0, h)


def _ip_net(v: Any) -> Optional[ipaddress.IPv4Network]:
    try:
        return ipaddress.ip_network(str(v), strict=False)
    except ValueError:
        return None


def _exact_ip(v: Any) -> Optional[str]:
    if v is None:
        return None
    s = str(v)
    if "/" in s:
        net = _ip_net(s)
        return str(net.network_address) if net is not None and net.prefixlen == 32 else None
    return s


def _values_overlap(field: str, a: Any, b: Any) -> bool:
    if a == b:
        return True
    sa, sb = str(a), str(b)
    if "/" not in sa and "/" not in sb:
        return False
    if field.startswith("ipv4") or field.startswith("arp_"):
        na, nb = _ip_net(sa), _ip_net(sb)
        if na is not None and nb is not None:
            return na.overlaps(nb)
    # ASSUMPTION: other masked fields (e.g. MAC masks) are treated as overlapping (conservative)
    return True


def matches_overlap(m1: Dict[str, Any], m2: Dict[str, Any]) -> bool:
    """Two OpenFlow matches overlap if every field present in both can take a common value
    (a field absent from one match is a wildcard there)."""
    return all(_values_overlap(k, m1[k], m2[k]) for k in set(m1) & set(m2))


def _is_masked(match: Dict[str, Any]) -> bool:
    return any(type(v) is not int and "/" in str(v) for v in match.values())


def _hkey(v: Any) -> Any:
    """Hashable key of a canonical match value: ints and strings as they are (never equal to
    each other), anything else through JSON in a tagged tuple (never equal to an int or str)."""
    t = type(v)
    if t is int or t is str:
        return v
    return ("j", json.dumps(v, sort_keys=True))


_FEW_VALUES = frozenset(("eth_type", "ip_proto"))


def count_priority_conflicts(rules: Sequence[tuple]) -> int:
    """Unordered pairs of rules (table_id, priority, match, action[, masked]) in the same table with the
    same priority, overlapping matches and different actions.

    Masked rules are compared with every rule of their (table, priority) group; exact rules
    with each other through a hash on the fields the two field sets share (two exact rules
    with the same field set overlap only if identical, which OpenFlow forbids).
    """
    groups: Dict[Tuple[int, int], List[Tuple[Dict[str, Any], str, bool]]] = defaultdict(list)
    for rule in rules:
        table, prio, match, action = rule[:4]
        is_m = rule[4] if len(rule) > 4 else _is_masked(match)
        groups[(int(table), int(prio))].append((match, action, is_m))
    total = 0
    for items in groups.values():
        if len(items) < 2:
            continue
        if len({a for _, a, _ in items}) == 1:
            continue                      # one action in the group: no conflict possible
        masked = [(m, a) for m, a, is_m in items if is_m]
        exact = [(m, a) for m, a, is_m in items if not is_m]
        for i, (m, a) in enumerate(masked):
            for m2, a2 in masked[i + 1:] + exact:
                if a != a2 and matches_overlap(m, m2):
                    total += 1
        by_keys: Dict[frozenset, List[Tuple[Dict[str, Any], str]]] = defaultdict(list)
        for m, a in exact:
            by_keys[frozenset(m)].append((m, a))
        keysets = list(by_keys)
        values: Dict[Tuple[frozenset, str], set] = {}

        def vals(ks: frozenset, k: str) -> set:
            v = values.get((ks, k))
            if v is None:
                v = values[(ks, k)] = {_hkey(m[k]) for m, _ in by_keys[ks]}
            return v
        for i, ka in enumerate(keysets):
            for kb in keysets[i + 1:]:
                common = sorted(ka & kb)
                # no rule of one field set can equal a rule of the other on a shared field with
                # disjoint values (e.g. ip_proto 6 vs 17): no overlapping pair, skip the index.
                # Fields with few values (ip_proto, eth_type) are tried first.
                if any(vals(ka, k).isdisjoint(vals(kb, k))
                       for k in sorted(common, key=lambda k: (k not in _FEW_VALUES, k))):
                    continue
                index: Dict[tuple, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
                for m, a in by_keys[ka]:
                    index[tuple([_hkey(m[k]) for k in common])][a] += 1
                for m, a in by_keys[kb]:
                    hits = index.get(tuple([_hkey(m[k]) for k in common]))
                    if hits:
                        total += sum(n for act, n in hits.items() if act != a)
    return total


@dataclass
class _Rule:
    key: Tuple
    flow: FlowStat
    match: Dict[str, Any]
    action: str
    src_ip: Optional[str]          # exact address or None
    dst_ip: Optional[str]
    src_any: Optional[str]         # value as written (exact or masked)
    dst_any: Optional[str]
    proto: Optional[int]
    sport: Optional[int]
    dport: Optional[int]
    in_port: Optional[int]
    out_ports: Tuple[int, ...]
    is_ip: bool
    masked: bool = False
    terminal: bool = True          # no goto: the rule decides the fate of the packet
    ckind: Optional[int] = None    # cookie kind (snapshot.cookie_kind)
    ingress: bool = False          # reactive rule at the ingress switch of its flow
    d_pkts: float = 0.0
    d_bytes: float = 0.0
    new: bool = False
    dur: float = 0.0               # flow.duration, computed once per snapshot

    @property
    def five(self) -> Tuple:
        return (self.src_ip, self.dst_ip, self.proto, self.sport, self.dport)


def _int_or_none(v: Any) -> Optional[int]:
    if v is None or "/" in str(v):
        return None
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def _fast_canonical(match: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """canonical_match for the common case (exact ints and dotted addresses): no conversion
    needed; None when any value needs the general path (masks, digit strings, floats...)."""
    for v in match.values():
        t = type(v)
        if t is int:
            continue
        if t is str and v and not v.isdigit() and "/" not in v and v == v.strip().lower():
            continue
        return None
    return match


def _parse_static(f: FlowStat) -> tuple:
    """Everything of a rule that does not change between snapshots (positional _Rule fields
    after ``flow``, up to and including ``ingress``), plus its identity key. The cookie is part
    of the parse-cache key, so the cookie-derived fields stay valid for a cache hit."""
    raw = f.match or {}
    m = _fast_canonical(raw)
    masked = False
    if m is None:
        m = canonical_match(raw)
        masked = _is_masked(m)
    items = tuple(sorted(m.items(), key=lambda kv: kv[0]))
    try:
        key = (int(f.table_id), int(f.priority), items)
        hash(key)
    except TypeError:          # unhashable value (lists): fall back to a JSON key
        key = (int(f.table_id), int(f.priority), json.dumps(m, sort_keys=True))
    src_any, dst_any = m.get("ipv4_src"), m.get("ipv4_dst")
    is_ip = m.get("eth_type") == ETH_IPV4 and (src_any is not None or dst_any is not None)
    return key, (m, action_string(f.actions), _exact_ip(src_any), _exact_ip(dst_any),
                 None if src_any is None else str(src_any), None if dst_any is None else str(dst_any),
                 _int_or_none(m.get("ip_proto")), _int_or_none(m.get("tcp_src", m.get("udp_src"))),
                 _int_or_none(m.get("tcp_dst", m.get("udp_dst"))), _int_or_none(m.get("in_port")),
                 tuple(int(p) for p in (f.out_ports or [])), is_ip, masked, f.is_terminal,
                 cookie_kind(f.cookie), is_reactive_ingress(f.cookie))


def parse_rule(f: FlowStat) -> _Rule:
    key, static = _parse_static(f)
    return _Rule(key, f, *static)


def _cache_key(f: FlowStat):
    """Cheap identity of a reported rule for the parse cache (None = do not cache)."""
    try:
        k = (f.table_id, f.priority, f.cookie, tuple(f.match.items()), tuple(f.actions), tuple(f.out_ports))
        hash(k)
        return k
    except TypeError:
        return None


def _rate(now: Any, before: Any, dt: float) -> float:
    if now is None or before is None or dt <= 0:
        return NAN
    return max(0.0, float(now) - float(before)) / dt


# =================================================================== collector
class FeatureCollector:
    """Stateful conversion Snapshot -> TelemetryMessage (one call per tick).

    topology : the topology held by the twin (node / edge order of the message).
    tick_s : telemetry tick Δ (100 ms).
    tcam_capacity : flow-table limit used when a switch reports no max_entries
        (default GeneratorCfg.tcam_capacity).
    warmup_s : delay baselines are the median over the first ``warmup_s`` seconds
        (default GeneratorCfg.warmup_s) unless ``end_warmup()`` is called earlier.
    handshake_window_s : how long a new TCP flow waits for its reverse flow (~1 s).
    origin : run start on the PTP clock, a multiple of Δ (run_scenario.py snaps it to the
        grid); tick k covers [origin + kΔ, origin + (k+1)Δ). None = the first snapshot
        ends tick 0.
    reactive_cookie_excluded : exclude reactive rules from version_divergence.
    """

    def __init__(self, topology: Topology, tick_s: float = 0.1, tcam_capacity: Optional[int] = None,
                 warmup_s: Optional[float] = None, handshake_window_s: float = 1.0,
                 origin: Optional[float] = None, max_handshake_packets: int = 2,
                 max_reverse_packets: int = 1, reactive_cookie_excluded: bool = True,
                 timestamp_mode: str = "measured", defer_flows: bool = False):
        gen = GeneratorCfg()
        if timestamp_mode not in ("measured", "grid"):
            raise ValueError("timestamp_mode must be 'measured' or 'grid'")
        # "measured": message timestamp = time the Ryu app sent the statistics requests;
        # "grid": the nominal grid time of the tick end (use when the measured offset is
        # scheduling jitter of the app rather than clock error; both are kept in meta)
        self.timestamp_mode = timestamp_mode
        self.topo = topology
        self.tick_s = float(tick_s)
        self.tcam_capacity = int(tcam_capacity if tcam_capacity is not None else gen.tcam_capacity)
        self.warmup_s = float(warmup_s if warmup_s is not None else gen.warmup_s)
        self.handshake_window_s = float(handshake_window_s)
        # ASSUMPTION: OpenFlow statistics carry no TCP flags; a new TCP flow with at most
        # 2 packets and no answering reverse flow within ~1 s counts as a failed handshake.
        # A reverse flow "answers" only if it carried more than max_reverse_packets packets
        # (default 1), so that SYN -> RST and SYN -> SYN-ACK without completion also count as
        # failed; max_reverse_packets = -1 gives the literal rule (any reverse flow answers).
        self.max_handshake_packets = int(max_handshake_packets)
        self.max_reverse_packets = int(max_reverse_packets)
        self.reactive_cookie_excluded = reactive_cookie_excluded
        self.origin = origin
        self.n_nodes, self.n_edges = topology.n_nodes, topology.n_edges
        self.switches = topology.switches
        self.hosts = topology.hosts
        self.controller = topology.controller
        self.port_nb: Dict[str, Dict[int, str]] = {s: {p: nb for nb, p in ports.items()}
                                                   for s, ports in assign_ports(topology).items()}
        self.ip_host: Dict[str, str] = {ip: h for h, (ip, _) in host_addresses(topology).items()}
        self.host_ip: Dict[str, str] = {h: ip for ip, h in self.ip_host.items()}
        self.host_sw: Dict[str, str] = {h: topology.attached_switch(h) for h in self.hosts}
        self.degree = topology.degree()
        self.betweenness = topology.betweenness()
        self.observed_edges: Dict[str, List[int]] = {sw: [] for sw in self.switches}
        for e in range(self.n_edges):
            o = self.observer(e)
            if o is not None:
                self.observed_edges[o].append(e)
        # state between snapshots
        self.seq = 0
        self.last_k: Optional[int] = None
        self.t_first: Optional[float] = None
        self.warmup_over = False
        self.prev_rules: Dict[str, Dict[Tuple, Tuple[float, float, float]]] = {}
        self.prev_ports: Dict[str, Tuple[float, Dict[int, Any]]] = {}
        self.prev_ctrl: Dict[str, Tuple[float, Dict[str, Any]]] = {}
        self.delay_samples: Dict[int, List[float]] = defaultdict(list)
        self.delay_base: Dict[int, float] = {}
        self.approved: Dict[str, Set[str]] = {}
        self.policy_key: Optional[str] = None
        self.policy_version: Optional[int] = None
        self.pending: List[Tuple[float, str, Tuple]] = []           # (due time, switch, 5-tuple)
        self.five_seen: Dict[str, Dict[Tuple, float]] = defaultdict(dict)
        self.five_pkts: Dict[str, Dict[Tuple, float]] = defaultdict(dict)
        self.unknown_links: Set[Tuple[str, str]] = set()
        self.parse_cache: Dict[str, Dict[Any, tuple]] = {}
        # deferred flow tables (see the module doc)
        self.defer_flows = bool(defer_flows)
        self._flow_queue: List[Tuple[str, SwitchStats, float, Optional[Set[str]]]] = []
        self._flow_out: Optional[Tuple[np.ndarray, np.ndarray]] = None

    # --------------------------------------------------------------- control
    def set_origin(self, t0: float) -> None:
        self.origin = float(t0)

    def end_warmup(self) -> None:
        """Freeze delay baselines at the median of the samples collected so far."""
        for e, xs in self.delay_samples.items():
            if xs:
                self.delay_base[e] = float(np.median(xs))
        self.warmup_over = True

    def tick_of(self, snap: Snapshot) -> int:
        """Tick of the interval that ends at the snapshot's grid point.

        The Ryu app polls on a grid of the (PTP) clock: grid point k is at k·Δ seconds and
        ``snap.tick`` = k. With run start ``origin`` (itself a grid point) the interval that
        ends at grid point k is tick k − origin/Δ − 1, so the twin's tick_end(tick) equals the
        grid time. Scheduling jitter shows in ``timestamp`` (actual send time), not in the tick.
        """
        k = int(snap.tick)
        if self.origin is None:
            self.origin = (k - 1) * self.tick_s       # first snapshot ends tick 0
        return k - int(round(self.origin / self.tick_s)) - 1

    # -------------------------------------------------------------- mapping
    def _refresh_ports(self, snap: Snapshot) -> None:
        for link in snap.links or []:
            for a, pa, b in ((link.src, link.src_port, link.dst), (link.dst, link.dst_port, link.src)):
                if a in self.port_nb and b in self.topo.index:
                    if (a, b) in self.topo.edge_pos:
                        self.port_nb[a][int(pa)] = b
                    else:
                        self.unknown_links.add((a, b))
        for h in snap.hosts or []:
            if h.name in self.host_sw and h.switch in self.port_nb:
                self.port_nb[h.switch][int(h.port)] = h.name
                if h.ipv4:
                    self.ip_host[str(h.ipv4)] = h.name
                    self.host_ip[h.name] = str(h.ipv4)

    def edge_of_port(self, switch: str, port: Optional[int], outgoing: bool) -> Optional[int]:
        """Directed edge behind a switch port: switch -> nb (outgoing) or nb -> switch."""
        if port is None:
            return None
        nb = self.port_nb.get(switch, {}).get(int(port))
        if nb is None:
            return None
        return self.topo.edge_pos.get((switch, nb) if outgoing else (nb, switch))

    def observer(self, e: int) -> Optional[str]:
        """Switch at which directed data edge e is observed."""
        u, v, t, _ = self.topo.directed[e]
        if t is not EdgeType.DATA:
            return None
        if self.topo.role_of(u) is Role.SWITCH:
            return u
        return v if self.topo.role_of(v) is Role.SWITCH else None

    # --------------------------------------------------------------- policy
    def _approved_set(self, snap: Snapshot) -> Optional[Set[str]]:
        pol = snap.policy
        if pol is not None:
            if pol.approved is not None:
                key = pol.digest or f"v{pol.version}"
                self.approved[key] = set(pol.approved)
                self.policy_key = key
            elif pol.digest is not None and pol.digest in self.approved:
                self.policy_key = pol.digest
            self.policy_version = pol.version
        return self.approved.get(self.policy_key) if self.policy_key else None

    # --------------------------------------------------------------- delays
    def _delay_residual(self, e: int, measured: Optional[float]) -> float:
        if measured is None or not np.isfinite(measured):
            return NAN
        measured = float(measured)
        if not self.warmup_over:
            self.delay_samples[e].append(measured)
            return measured - float(np.median(self.delay_samples[e]))
        base = self.delay_base.get(e)
        if base is None:
            # ASSUMPTION: an edge without warm-up samples takes its first measurement as baseline
            base = self.delay_base[e] = measured
        return measured - base

    # =============================================================== update
    def update(self, snap: Snapshot, received_at: Optional[float] = None) -> TelemetryMessage:
        """One message per snapshot; raises StaleSnapshot for a snapshot that is not newer than
        the previous one (its tick would be rejected by the twin as out of sequence)."""
        if self.last_k is not None and int(snap.tick) <= self.last_k:
            raise StaleSnapshot(f"snapshot tick {snap.tick} is not after {self.last_k}")
        self.last_k = int(snap.tick)
        t = float(snap.timestamp)
        if self.t_first is None:
            self.t_first = t
        if not self.warmup_over and t - self.t_first >= self.warmup_s:
            self.end_warmup()
        self._refresh_ports(snap)
        idx = self.topo.index
        nv = np.full((self.n_nodes, N_NODE_FEATURES), NAN)
        ev = np.full((self.n_edges, N_EDGE_FEATURES), NAN)
        nv[:, NI["degree"]] = self.degree
        nv[:, NI["betweenness"]] = self.betweenness

        approved = self._approved_set(snap)
        by_name = {s.name: s for s in snap.switches}
        pin_rates: List[float] = []
        fm_rates: List[float] = []
        edge_rules: Dict[int, Dict[Tuple, _Rule]] = defaultdict(dict)
        pair_sw: Dict[Tuple[str, str], Set[str]] = defaultdict(set)
        rule_pair: Dict[Tuple[str, Tuple], Tuple[Optional[str], Optional[str]]] = {}

        for s in self.switches:
            sw = by_name.get(s)
            if sw is None or not sw.connected:
                pin_rates.append(NAN)
                fm_rates.append(NAN)
                continue
            pin, fm = self._control(s, sw, t, ev)
            pin_rates.append(pin)
            fm_rates.append(fm)
            self._table(s, sw, nv)
            # counters are differenced over the times the stats were requested (a reply that
            # missed its own tick arrives with the next snapshot, stamped with its request time)
            if sw.ports is not None:
                self._ports(s, sw, sw.ports_t if sw.ports_t is not None else t, nv, ev)
            if sw.flows is not None:
                t_flows = sw.flows_t if sw.flows_t is not None else t
                if self.defer_flows:
                    self._flow_queue.append((s, sw, t_flows, approved))
                else:
                    self._flows(s, sw, t_flows, nv, approved, edge_rules, pair_sw, rule_pair)

        # controller (sum over switches; NaN unless every switch reported)
        if self.controller is not None:
            ci = idx[self.controller]
            if pin_rates and not np.isnan(pin_rates).any():
                nv[ci, NI["packet_in_rate"]] = float(np.sum(pin_rates))
            if fm_rates and not np.isnan(fm_rates).any():
                nv[ci, NI["flow_mod_rate"]] = float(np.sum(fm_rates))
            if snap.controller is not None:
                if snap.controller.cpu_percent is not None:
                    nv[ci, NI["cpu_util"]] = float(snap.controller.cpu_percent)
                if snap.controller.mem_percent is not None:
                    nv[ci, NI["mem_util"]] = float(snap.controller.mem_percent)

        # flow features per data edge (deferred: those of the tables queued with the previous snapshot)
        if self.defer_flows:
            if self._flow_out is not None:
                fnv, fev = self._flow_out
                nv = np.where(np.isnan(fnv), nv, fnv)
                ev = np.where(np.isnan(fev), ev, fev)
                self._flow_out = None
        else:
            stretch = self._pair_stretch(pair_sw)
            for e, rules in edge_rules.items():
                self._edge_flows(e, list(rules.values()), rule_pair, stretch, ev)

        # data-edge delays: one entry per measured direction (switch links: probe frames between
        # switches; host links: ARP round trip, reported for both directions by the app)
        for link in snap.links or []:
            if link.delay_ms is None:
                continue
            e = self.topo.edge_pos.get((link.src, link.dst))
            if e is not None and self.topo.directed[e][2] is EdgeType.DATA:
                ev[e, EI["delay_residual"]] = self._delay_residual(e, link.delay_ms)

        tick = self.tick_of(snap)
        grid_t = self.origin + (tick + 1) * self.tick_s
        msg = TelemetryMessage(
            seq=self.seq, tick=tick, timestamp=t if self.timestamp_mode == "measured" else grid_t,
            received_at=float(received_at) if received_at is not None else time.time(),
            node_values=nv, edge_values=ev, schema_version=SCHEMA_VERSION,
            topology_version=int(self.topo.version),
            meta=dict(snapshot_seq=int(snap.seq), measured_at=t, grid_time=grid_t,
                      policy_version=self.policy_version, unknown_links=sorted(self.unknown_links)))
        self.seq += 1
        return msg

    def finish(self) -> bool:
        """Deferred mode: turn the flow tables queued by the last ``update`` into flow features
        for the next message. Returns True if there was anything to do."""
        if not self._flow_queue:
            return False
        nv = np.full((self.n_nodes, N_NODE_FEATURES), NAN)
        ev = np.full((self.n_edges, N_EDGE_FEATURES), NAN)
        edge_rules: Dict[int, Dict[Tuple, _Rule]] = defaultdict(dict)
        pair_sw: Dict[Tuple[str, str], Set[str]] = defaultdict(set)
        rule_pair: Dict[Tuple[str, Tuple], Tuple[Optional[str], Optional[str]]] = {}
        for s, sw, t_flows, approved in self._flow_queue:
            self._flows(s, sw, t_flows, nv, approved, edge_rules, pair_sw, rule_pair)
        self._flow_queue = []
        stretch = self._pair_stretch(pair_sw)
        for e, rules in edge_rules.items():
            self._edge_flows(e, list(rules.values()), rule_pair, stretch, ev)
        if self._flow_out is not None:          # tables of two snapshots before one message: newest wins
            onv, oev = self._flow_out
            nv = np.where(np.isnan(nv), onv, nv)
            ev = np.where(np.isnan(ev), oev, ev)
        self._flow_out = (nv, ev)
        return True

    # ----------------------------------------------------------- per switch
    def _control(self, s: str, sw: SwitchStats, t: float, ev: np.ndarray) -> Tuple[float, float]:
        now = dict(packet_in=sw.packet_in, packet_in_bytes=sw.packet_in_bytes,
                   flow_mod=sw.flow_mod, flow_mod_bytes=sw.flow_mod_bytes)
        prev = self.prev_ctrl.get(s)
        if prev is not None and t > prev[0]:
            rates = {k: _rate(v, prev[1].get(k), t - prev[0]) for k, v in now.items()}
        else:
            rates = {k: NAN for k in now}
        self.prev_ctrl[s] = (t, now)
        c = self.controller
        if c is not None:
            up, down = self.topo.edge_pos.get((s, c)), self.topo.edge_pos.get((c, s))
            # control channel: OpenFlow messages; Packet-In on switch -> controller,
            # Flow-Mod on controller -> switch
            if up is not None:
                ev[up, EI["packet_rate"]] = rates["packet_in"]
                ev[up, EI["byte_rate"]] = rates["packet_in_bytes"]
            if down is not None:
                ev[down, EI["packet_rate"]] = rates["flow_mod"]
                ev[down, EI["byte_rate"]] = rates["flow_mod_bytes"]
            # control-channel delay: OpenFlow echo round trip (same value on both directions)
            if up is not None:
                r = self._delay_residual(up, sw.echo_rtt_ms)
                ev[up, EI["delay_residual"]] = r
                if down is not None:
                    ev[down, EI["delay_residual"]] = r
        return rates["packet_in"], rates["flow_mod"]

    def _table(self, s: str, sw: SwitchStats, nv: np.ndarray) -> None:
        ni = self.topo.index[s]
        if sw.table is not None and sw.table.active_count is not None:
            cap = sw.table.max_entries
            if not cap or cap >= _NO_LIMIT:
                cap = self.tcam_capacity
            nv[ni, NI["tcam_util"]] = float(sw.table.active_count) / float(cap)
        elif sw.flows is not None:
            nv[ni, NI["tcam_util"]] = len(sw.flows) / float(self.tcam_capacity)

    def _ports(self, s: str, sw: SwitchStats, t: float, nv: np.ndarray, ev: np.ndarray) -> None:
        ni = self.topo.index[s]
        ports = {int(p.port_no): p for p in sw.ports or []}
        qlens = [float(p.queue_len) for p in ports.values() if p.queue_len is not None]
        # ASSUMPTION: queue occupancy only when the stand reports the egress qdisc backlog
        # (tc -s qdisc) in packets; OpenFlow port statistics have no queue length -> NaN.
        nv[ni, NI["queue_occupancy"]] = max(qlens) if qlens else NAN
        prev = self.prev_ports.get(s)
        self.prev_ports[s] = (t, ports)
        if prev is None or t <= prev[0]:
            return
        dt, before = t - prev[0], prev[1]
        drops = 0.0
        for no, p in ports.items():
            q = before.get(no)
            if q is None:
                continue
            # ASSUMPTION: buffer overflows = tx_dropped of OVS (+ qdisc drops when reported)
            d = _rate(p.tx_dropped, q.tx_dropped, dt)
            drops += 0.0 if np.isnan(d) else d
            if p.qdisc_drops is not None and q.qdisc_drops is not None:
                drops += _rate(p.qdisc_drops, q.qdisc_drops, dt)
            out_e = self.edge_of_port(s, no, outgoing=True)
            if out_e is not None:
                ev[out_e, EI["packet_rate"]] = _rate(p.tx_packets, q.tx_packets, dt)
                ev[out_e, EI["byte_rate"]] = _rate(p.tx_bytes, q.tx_bytes, dt)
            in_e = self.edge_of_port(s, no, outgoing=False)
            if in_e is not None and self.observer(in_e) == s:   # host -> switch edges
                ev[in_e, EI["packet_rate"]] = _rate(p.rx_packets, q.rx_packets, dt)
                ev[in_e, EI["byte_rate"]] = _rate(p.rx_bytes, q.rx_bytes, dt)
        nv[ni, NI["buffer_overflows"]] = drops
        for e in self.observed_edges[s]:
            r = ev[e, EI["packet_rate"]]
            if np.isfinite(r):
                # ASSUMPTION: as in the synthetic generator, iat_mean = 1 / max(packet_rate, 1 pkt/s)
                # and iat_var = iat_mean^2 (Poisson approximation); OpenFlow counters give no
                # per-packet times
                iat = 1.0 / max(r, 1.0)
                ev[e, EI["iat_mean"]] = iat
                ev[e, EI["iat_var"]] = iat * iat

    def _flows(self, s: str, sw: SwitchStats, t: float, nv: np.ndarray, approved: Optional[Set[str]],
               edge_rules: Dict[int, Dict[Tuple, _Rule]], pair_sw: Dict[Tuple[str, str], Set[str]],
               rule_pair: Dict[Tuple[str, Tuple], Tuple[Optional[str], Optional[str]]]) -> None:
        idx = self.topo.index
        ni = idx[s]
        cache = self.parse_cache.get(s, {})
        new_cache = {}
        rules = []
        for f in sw.flows or []:
            ck = _cache_key(f)
            hit = cache.get(ck) if ck is not None else None
            if hit is None:
                hit = _parse_static(f)
            if ck is not None:
                new_cache[ck] = hit
            rules.append(_Rule(hit[0], f, *hit[1]))
        self.parse_cache[s] = new_cache       # only rules still installed are kept
        prev = self.prev_rules.get(s)
        cur: Dict[Tuple, Tuple[float, float, float]] = {}
        for r in rules:
            f = r.flow
            dur = r.dur = f.duration
            cur[r.key] = (float(f.packet_count), float(f.byte_count), dur)
            if prev is None:
                continue
            p = prev.get(r.key)
            if p is None or dur + 1e-3 < p[2] or f.packet_count < p[0]:
                r.new = True        # first seen (or re-installed) since the previous snapshot
                r.d_pkts, r.d_bytes = float(f.packet_count), float(f.byte_count)
                if r.ingress:
                    # the first packet of the flow went to the controller (Packet-In / Packet-Out)
                    # and is not in the counter of the rule at the ingress switch
                    r.d_pkts += 1.0
            else:
                r.d_pkts, r.d_bytes = float(f.packet_count) - p[0], float(f.byte_count) - p[1]
        self.prev_rules[s] = cur

        # ------------- policy features (no deltas needed)
        ip_rules = [r for r in rules if r.is_ip]
        # ASSUMPTION: rule age = mean duration of installed IPv4 rules, without the app's static
        # baseline rules (table-miss, ARP, approved ACL), which would otherwise dominate the mean
        ages = [r.dur for r in ip_rules if r.ckind != KIND_BASELINE]
        nv[ni, NI["rule_age"]] = float(np.mean(ages)) if ages else 0.0
        nv[ni, NI["priority_conflicts"]] = float(count_priority_conflicts(
            [(r.flow.table_id, r.flow.priority, r.match, r.action, r.masked) for r in rules if r.match]))
        if approved is not None:
            considered = [r for r in rules
                          if not (self.reactive_cookie_excluded and r.ckind == KIND_REACTIVE)]
            bad = sum(rule_signature(s, r.match, r.flow.priority, r.flow.actions) not in approved
                      for r in considered)
            nv[ni, NI["version_divergence"]] = (bad / len(considered)) if considered else 0.0

        # ------------- failed handshakes (history buffer)
        hs = self._handshakes(s, t, ip_rules, first=prev is None)

        if prev is None:
            return      # no deltas yet: distribution and flow features stay NaN

        # ------------- distribution features
        # flows observed in the tick: IPv4 rules that counted packets since the previous snapshot
        observed = [r for r in ip_rules if r.d_pkts > 0 and r.terminal]
        src_c: Dict[str, float] = defaultdict(float)
        dst_c: Dict[str, float] = defaultdict(float)
        for r in observed:
            src_c[r.src_any or "*"] += r.d_pkts
            dst_c[r.dst_any or "*"] += r.d_pkts
        # table misses for which no rule was installed (unknown destination, table full)
        misses = [(str(m[0]), str(m[1]), float(m[2])) for m in (sw.misses or []) if len(m) >= 3 and m[2]]
        for a, b, n in misses:
            src_c[a] += n
            dst_c[b] += n
        # ASSUMPTION: pairs left out by the app (misses_tail) have distinct addresses on both sides
        nv[ni, NI["src_entropy"]] = entropy_with_tail(list(src_c.values()), sw.misses_tail)
        nv[ni, NI["dst_entropy"]] = entropy_with_tail(list(dst_c.values()), sw.misses_tail)
        # ASSUMPTION: every unanswered miss pair is one new flow observed in this tick
        n_tail = float(sw.misses_tail[0]) if sw.misses_tail else 0.0
        n_obs = len(observed) + len(misses) + n_tail
        n_new = sum(r.new for r in observed) + len(misses) + n_tail
        nv[ni, NI["new_flow_share"]] = (n_new / n_obs) if n_obs else 0.0
        failed, evaluated = hs.get(s, (0, 0))
        nv[ni, NI["failed_handshake_share"]] = (failed / evaluated) if evaluated else 0.0
        by_dst: Dict[Optional[str], List[_Rule]] = defaultdict(list)
        by_src: Dict[Optional[str], List[_Rule]] = defaultdict(list)
        for r in observed:
            by_dst[r.dst_ip].append(r)
            by_src[r.src_ip].append(r)
        for h in self.hosts:
            if self.host_sw[h] != s:
                continue
            ip, hi = self.host_ip.get(h), idx[h]
            to_h = by_dst.get(ip, []) if ip is not None else [r for r in observed if r.dst_ip is None]
            from_h = by_src.get(ip, []) if ip is not None else [r for r in observed if r.src_ip is None]
            hsrc: Dict[str, float] = defaultdict(float)
            hdst: Dict[str, float] = defaultdict(float)
            for r in to_h:
                hsrc[r.src_any or "*"] += r.d_pkts
            for r in from_h:
                hdst[r.dst_any or "*"] += r.d_pkts
            n_miss = 0
            for a, b, n in misses:
                if b == ip:
                    hsrc[a] += n
                if a == ip:
                    hdst[b] += n
                n_miss += int(a == ip or b == ip)
            nv[hi, NI["src_entropy"]] = entropy_bits(list(hsrc.values()))
            nv[hi, NI["dst_entropy"]] = entropy_bits(list(hdst.values()))
            both = list({id(r): r for r in to_h + from_h}.values())
            n_obs = len(both) + n_miss
            nv[hi, NI["new_flow_share"]] = ((sum(r.new for r in both) + n_miss) / n_obs) if n_obs else 0.0
            failed, evaluated = hs.get(h, (0, 0))
            nv[hi, NI["failed_handshake_share"]] = (failed / evaluated) if evaluated else 0.0

        # ------------- rules -> edges observed at this switch
        for e in self.observed_edges[s]:
            edge_rules.setdefault(e, {})
        for r in observed:
            a = self.ip_host.get(r.src_ip) if r.src_ip else None
            b = self.ip_host.get(r.dst_ip) if r.dst_ip else None
            rule_pair[(s, r.key)] = (a, b)
            if a and b:
                pair_sw[(a, b)].add(s)
            for q in r.out_ports:
                e = self.edge_of_port(s, q, outgoing=True)
                if e is not None and self.observer(e) == s:
                    edge_rules[e][(s, r.key)] = r
            in_e = self.edge_of_port(s, r.in_port, outgoing=False)
            if in_e is None and a is not None and self.host_sw.get(a) == s:
                in_e = self.topo.edge_pos.get((a, s))     # rule without in_port: source host's link
            if in_e is not None and self.observer(in_e) == s:
                edge_rules[in_e][(s, r.key)] = r

    def _handshakes(self, s: str, t: float, ip_rules: List[_Rule], first: bool) -> Dict[str, Tuple[int, int]]:
        """Resolve pending new TCP flows of switch s whose window has elapsed.

        Returns node -> (failed, evaluated) for the switch and its attached hosts (a flow
        counts for both of its end hosts that are attached to s).
        """
        seen, pkts = self.five_seen[s], self.five_pkts[s]
        for r in ip_rules:
            if r.src_ip is None or r.dst_ip is None:
                continue
            five = (r.src_ip, r.dst_ip, r.proto, r.sport, r.dport)
            if five not in seen:
                seen[five] = t
                if not first and r.proto == TCP and r.ckind in (None, KIND_REACTIVE):
                    self.pending.append((t + self.handshake_window_s, s, five))
            # packets of the flow at this switch; the first packet of a flow bypassed the rule at
            # its ingress switch (Packet-In / Packet-Out), so it is added back there
            n = float(r.flow.packet_count) + (1.0 if r.ingress else 0.0)
            if n > pkts.get(five, 0.0):
                pkts[five] = n
            elif five not in pkts:
                pkts[five] = 0.0 if n <= 0.0 else n
        out: Dict[str, List[int]] = defaultdict(lambda: [0, 0])
        keep = []
        for due, sname, five in self.pending:
            if sname != s or due > t + 1e-9:
                keep.append((due, sname, five))
                continue
            rev = (five[1], five[0], five[2], five[4], five[3])
            answered = (rev in seen and seen[rev] <= due + 1e-9
                        and pkts.get(rev, 0.0) > self.max_reverse_packets)
            failed = (not answered) and pkts.get(five, 0.0) <= self.max_handshake_packets
            nodes = {s}
            for addr in five[:2]:
                h = self.ip_host.get(addr)
                if h is not None and self.host_sw.get(h) == s:
                    nodes.add(h)
            for node in nodes:
                out[node][1] += 1
                out[node][0] += int(failed)
        self.pending = keep
        present = {r.five for r in ip_rules}
        horizon = t - 2.0 * self.handshake_window_s
        for five in [k for k, ts in seen.items() if k not in present and ts < horizon]:
            seen.pop(five, None)
            pkts.pop(five, None)
        return {k: (v[0], v[1]) for k, v in out.items()}

    def _pair_stretch(self, pair_sw: Dict[Tuple[str, str], Set[str]]) -> Dict[Tuple[str, str], float]:
        """Used / shortest hop count per (src host, dst host) pair.

        ASSUMPTION: the used path is the set of switches at which a rule of the pair carried
        packets in this tick (hops = switches + 1); the ratio is clipped at >= 1.
        """
        out = {}
        for (a, b), sws in pair_sw.items():
            if a == b:
                continue
            shortest = len(self.topo.path(a, b)) - 1
            if shortest > 0:
                out[(a, b)] = max(1.0, (len(sws) + 1) / shortest)
        return out

    def _edge_flows(self, e: int, rules: List[_Rule], rule_pair, stretch: Dict[Tuple[str, str], float],
                    ev: np.ndarray) -> None:
        """Flow features of a data edge from the rules (active in this tick) that carry it.

        ASSUMPTION: "active flow" = rule that counted packets in this tick; with no active
        flow the edge gets 0 (as in the synthetic generator) and path_stretch 1.0.
        """
        s = self.observer(e)
        if rules:
            ev[e, EI["flow_duration"]] = float(np.mean([r.dur for r in rules]))
            ev[e, EI["packets_per_flow"]] = float(np.mean([r.flow.packet_count for r in rules]))
            ev[e, EI["bytes_per_flow"]] = float(np.mean([r.flow.byte_count for r in rules]))
        else:
            ev[e, [EI["flow_duration"], EI["packets_per_flow"], EI["bytes_per_flow"]]] = 0.0
        w = acc = 0.0
        for r in rules:
            pair = rule_pair.get((s, r.key))
            if pair in stretch:
                w += r.d_pkts
                acc += r.d_pkts * stretch[pair]
        # ASSUMPTION: 1.0 when the path cannot be derived (no host-to-host rule with packets)
        ev[e, EI["path_stretch"]] = acc / w if w > 0 else 1.0
