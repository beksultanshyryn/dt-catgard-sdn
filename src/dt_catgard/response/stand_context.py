"""Twin state of the testbed for the response module: a ResponseContext from the raw Ryu snapshots.

The online twin of the stand (collector) turns every snapshot into node and edge features; the response
module needs more detail: the traffic aggregates on their paths, the rules of the policy table and the
table fill of every switch. ``StandTwinState`` keeps exactly that from the snapshots it is fed (live from
the Ryu app's UDP stream, or from a recording, snapshots.jsonl.gz):

  * rates of every rule from its packet and byte counters over the last RATE_WINDOW_S of flow tables of
    its switch (Open vSwitch updates rule counters of the kernel datapath in steps of about half a second,
    so rates over one polling interval of 0.3 s jump between 0 and twice the true rate); a reactive rule
    installed within the window also gets the first packet of its flow, which went to the controller and
    was forwarded with a Packet-Out, so it is not in the rule's counter. Port rates use the same interval;
  * aggregates: the reactive ingress rules (cookie: the switch whose Packet-In created the rule) summed by
    source, physical source (the host behind the input port), destination, protocol and destination
    port. A rule whose source address is not the address of the host on its input port has a spoofed
    source; destination ports above 1023 that are not services of the stand are pooled (None), so that
    a flood over many ports is one aggregate. Every aggregate also counts its rules installed within the
    rate window (new_flows) and their rate (new_rate, entries/s): the signature of flow-table saturation,
    which adds few packets but many entries;
  * table-miss traffic: what a host sent into its switch port (port counters) and no rule explains --
    packets dropped by the Packet-In limit of the switch, ARP, packets to addresses no host has -- as
    one aggregate with an unknown destination at that port, when it exceeds MIN_RESIDUAL_PPS. The
    residuals of a switch are validated against the switch's own count of table misses, the packet
    counter of the table-miss entry of table 1 (``table_miss_rate``; it counts every missed packet, also
    those the Packet-In rate limit of the switch then drops): residuals adding up to more than that are
    scaled down to it, so that packets no rule explains but that did not miss the tables are not taken
    for a flood. (Until 18.10.2026 a residual also had to exceed RESIDUAL_SHARE of the port's rate, which
    hid control-plane floods of several hundred packets/s on ports carrying thousands of legitimate
    packets/s; the share is now the fallback for switches whose table-miss entry is not seen);
  * the rules of the policy table (table 0) with their approval: the signature of every rule against
    the approved set of the snapshots' policy; required rules that are missing (an approved ACL deleted
    or changed) as entries that restore_policy would put back. Traffic matched by an unapproved rule is
    linked to it (FlowAggregate.via_rule): an aggregate whose packets the rule forwards, plus, for a rule
    that ends the pipeline (output or drop in table 0), the traffic counted by the rule itself. Rules of
    other ethertypes (LLDP, ARP, the IPv6 drop) are not part of this view: the response module's header
    space is IPv4, and such a rule would read as a wildcard rule there;
  * link loads from the port counters, table fill from the table statistics.

Suspicion of an aggregate is label-free: an exponentially weighted baseline of its packet rate learned on
the ticks outside attack episodes (``update_baseline``), suspicion = clip((rate - baseline) / rate, 0, 1),
as in pipeline/response_adapter.py; for flow-table saturation the share of the aggregate's entries that
are new within the window counts as well (see ``suspicion``), and its relevance to the class is the fan-out
test of ``relevance``: the initiator of many new entries towards several hosts, not a host that only
answers it. ``label_aggregates`` adds the ground truth of the scenario log (which aggregates belong to the
episode's attack) for scoring only; the response logic does not read it.
"""
from __future__ import annotations

import json
import math
from collections import defaultdict, deque
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..collector.ofbin import b64decode, decode_rows
from ..collector.snapshot import KIND_POLICY, cookie_kind, flow_row, is_reactive, is_reactive_ingress, rule_signature
from ..schema import EdgeType
from ..topology import Topology
from .context import FlowAggregate, LinkState, ResponseContext, Rule, SwitchState

PROTO = {1: "icmp", 6: "tcp", 17: "udp"}
# services of the stand: ports of the background (flowgen), the protected services, the attack set (v2)
SERVICE_PORTS = frozenset({22, 53, 80, 123, 161, 443, 2222, 3306, 4422, 5001, 5002, 5432, 6022, 8000, 8022, 8080})
MIN_RESIDUAL_PPS = 50.0     # table-miss traffic of a port below this is not an aggregate (ARP, IPv6 ND); also
                            # the tolerance of the residuals of a switch over its table-miss counter
RESIDUAL_SHARE = 0.2        # fallback without a table-miss counter: nor below this share of the port's rate
BASELINE_TAU_S = 30.0       # time constant of the suspicion baseline
RATE_WINDOW_S = 1.5         # rates over at least this span of flow tables (see the module docstring)
# ASSUMPTION: new reactive entries per second of one aggregate from which its source counts as an initiator of
# flow-table saturation (the background of the stand opens a few connections per second per pair; the attack
# kinds open hundreds)
NEW_FLOW_RATE_MIN = 20.0
TABLE_MISS_ACTIONS = ["output:controller"]   # actions of the table-miss entry of table 1 (dtcg_ryu.py)
# relevance of an aggregate that does not fit the detected class (see StandTwinState.relevance)
OTHER_RELEVANCE = {"DDoS": 0.2, "FlowTableSaturation": 0.2, "ControlPlaneFlood": 0.1, "PolicyViolation": 0.1}
ETH_IPV4, ETH_ARP, ETH_LLDP = 0x0800, 0x0806, 0x88CC
INSTALLED_COOKIE_BASE = 0xC0DE0000   # cookies the context gives installed rules (switch cookies may repeat, e.g. 0)
# OpenFlow match fields the response module's header space can express
EXPRESSIBLE = frozenset({"eth_type", "ipv4_src", "ipv4_dst", "ip_proto", "tcp_dst", "udp_dst", "in_port"})


def _rule_key(r: list) -> tuple:
    """Identity of a rule across flow tables: table, priority, cookie, match."""
    m = r[0] or {}
    try:
        items = tuple(sorted(m.items()))
        hash(items)
    except TypeError:                       # list values (masked fields): JSON form
        items = json.dumps(m, sort_keys=True)
    return (r[9], r[1], r[2], items)


def _dport_key(dport: Optional[int]) -> Optional[int]:
    if dport is None:
        return None
    d = int(dport)
    return d if d in SERVICE_PORTS or d < 1024 else None


class StandTwinState:
    def __init__(self, inventory: Dict[str, Any], topology: Topology, rate_window_s: float = RATE_WINDOW_S):
        self.inv = inventory
        self.topo = topology
        self.hosts = dict(inventory["hosts"])
        self.ip2host = {h["ip"]: name for name, h in self.hosts.items()}
        self.port_node: Dict[Tuple[str, int], str] = {}
        for sw, d in inventory["switches"].items():
            for p, node in d["ports"].items():
                self.port_node[(sw, int(p))] = node
        self.node_port = {(sw, node): p for (sw, p), node in self.port_node.items()}
        self.tables: Dict[str, deque] = defaultdict(deque)
        self.ports: Dict[str, deque] = defaultdict(deque)
        self._rates: Dict[str, list] = {}
        self.fill: Dict[str, Tuple[int, int]] = {}
        self.misses: Dict[str, list] = {}
        self.approved: Optional[set] = None
        self.required: Optional[set] = None
        self.policy_version = 0
        self.t: Optional[float] = None
        self.rate_window_s = rate_window_s
        self.baseline: Dict[tuple, float] = {}          # normal packet rate of every aggregate (key)
        self.baseline_new: Dict[tuple, float] = {}      # normal new-entry rate of every aggregate
        self._baseline_t: Optional[float] = None
        self.capacity = int(inventory.get("tcam_capacity") or 20000)
        self.delays: Dict[Tuple[str, str], float] = {}     # latest measured one-way delay of every link, ms
        self.pin: Dict[str, deque] = defaultdict(deque)       # (t, cumulative Packet-In) per switch
        self._of_cache: Dict[str, dict] = {}                   # decoder cache of the last binary table per switch
        self._prep_cache: Dict[str, Dict[str, Any]] = {}      # per-switch pass over the latest table (_prep)
        self._key_cache: Dict[int, Tuple[list, list]] = {}     # rule keys of every kept table, once per table
        self._prev_cache: Dict[str, Tuple[list, dict]] = {}    # key -> row of the oldest kept table per switch
        self._host_set = frozenset(self.hosts)

    # ------------------------------------------------------------ input
    def feed(self, snap: Dict[str, Any]) -> None:
        """One snapshot (the "snapshot" object of a recording line, or a live one)."""
        t = float(snap["timestamp"])
        for sw in snap.get("switches", []):
            name = sw["name"]
            if sw.get("ports") is not None:
                tp = float(sw.get("ports_t") or t)
                q = self.ports[name]
                q.append((tp, {int(p["port_no"]): (p.get("rx_packets", 0), p.get("rx_bytes", 0),
                                                   p.get("tx_packets", 0), p.get("tx_bytes", 0))
                               for p in sw["ports"]}))
                while len(q) > 2 and q[-1][0] - q[1][0] >= 2.0 * self.rate_window_s + 1.0:
                    q.popleft()
            if sw.get("packet_in") is not None:
                pq = self.pin[name]
                pq.append((t, float(sw["packet_in"])))
                while len(pq) > 2 and pq[-1][0] - pq[1][0] >= self.rate_window_s:
                    pq.popleft()
            tab = sw.get("table")
            if tab:
                self.fill[name] = (int(tab.get("active_count") or 0), int(tab.get("max_entries") or self.capacity))
            flows = sw.get("flows")
            if flows is None and sw.get("flows_of") is not None:
                # format dtcg-snapshot-2: the flow-stats entries as the switch sent them, decoded into the
                # rows the Ryu app sends as JSON otherwise (collector.ofbin)
                flows, self._of_cache[name] = decode_rows(b64decode(sw["flows_of"]), self._of_cache.get(name))
            if flows is not None:
                tf = float(sw.get("flows_t") or t)
                q = self.tables[name]
                q.append((tf, [flow_row(f) for f in flows]))
                # keep the newest table that is at least rate_window_s older than the latest one
                while len(q) > 2 and q[-1][0] - q[1][0] >= self.rate_window_s:
                    self._key_cache.pop(id(q.popleft()[1]), None)
                self._rates.pop(name, None)
                self._prep_cache.pop(name, None)
                self.misses[name] = list(sw.get("misses") or [])
        for lk in snap.get("links") or []:
            if lk.get("delay_ms") is not None:
                self.delays[(lk["src"], lk["dst"])] = float(lk["delay_ms"])
        pol = snap.get("policy")
        if pol:
            self.policy_version = int(pol.get("version") or 0)
            if pol.get("approved") is not None:
                self.approved = set(pol["approved"])
            if pol.get("required") is not None:
                self.required = set(pol["required"])
        self.t = t

    def ready(self) -> bool:
        """Flow tables of every switch over the rate window (rates of every rule known)."""
        return all(len(self.tables.get(s, ())) >= 2 and self.tables[s][-1][0] - self.tables[s][0][0]
                   >= 0.9 * self.rate_window_s for s in self.topo.switches)

    def _window(self, sw: str) -> Tuple[Optional[float], Optional[float]]:
        q = self.tables.get(sw)
        if not q:
            return None, None
        return (q[0][0] if len(q) >= 2 else None), q[-1][0]

    def _span(self, sw: str) -> float:
        """Length of the rate window of switch sw (the window itself if only one table is kept)."""
        t0, t1 = self._window(sw)
        return max(t1 - t0, 0.1) if t0 is not None and t1 is not None else self.rate_window_s

    # ------------------------------------------------------------ rates
    def _rule_rates(self, sw: str) -> List[Tuple[list, float, float, bool]]:
        """(row, packets/s, bytes/s, new) of every rule of the latest flow table of switch sw, from the
        counters of the oldest kept table (at least rate_window_s before) to the latest."""
        if sw in self._rates:
            return self._rates[sw]
        q = self.tables.get(sw)
        if not q:
            return []
        t2, rows2 = q[-1]
        t1, rows1 = (q[0] if len(q) >= 2 else (None, []))
        dt = (t2 - t1) if t1 is not None else 0.0
        prev = self._prev(sw, rows1)
        out = []
        for r, key in zip(rows2, self._keys(rows2)):
            p = prev.get(key)
            if p is not None and dt > 0 and r[3] >= p[3]:
                out.append((r, (r[3] - p[3]) / dt, max(0.0, r[4] - p[4]) / dt, False))
                continue
            # a rule not in the older table: installed within the window (its whole life is inside it, so
            # its packets count over the window), or older but not reported before (over its age)
            dur = float(r[5]) + float(r[6]) * 1e-9
            pk, by = float(r[3]), float(r[4])
            if dt > 0 and dur <= dt:
                span = dt
                if is_reactive_ingress(r[2]):       # the first packet went through the controller
                    pk, by = pk + 1.0, by + (by / pk if pk > 0 else 64.0)
            else:
                span = max(dur, 0.1)
            out.append((r, pk / span, by / span, True))
        self._rates[sw] = out
        return out

    def _keys(self, rows: list) -> list:
        """_rule_key of every row of one kept flow table, computed once per table: a table is the newest of
        its switch once and then the oldest of the rate window for up to ~5 rate computations."""
        k = self._key_cache.get(id(rows))
        if k is not None and k[0] is rows:
            return k[1]
        keys = [_rule_key(r) for r in rows]
        self._key_cache[id(rows)] = (rows, keys)
        return keys

    def _prev(self, sw: str, rows1: list) -> dict:
        """key -> row of the oldest kept table of switch sw ({_rule_key(r): r for r in rows1}: the last row
        of a key wins), built once while that table stays the oldest."""
        c = self._prev_cache.get(sw)
        if c is not None and c[0] is rows1:
            return c[1]
        prev = dict(zip(self._keys(rows1), rows1))
        self._prev_cache[sw] = (rows1, prev)
        return prev

    def _prep(self, sw: str) -> Dict[str, Any]:
        """One pass over the latest flow table of switch sw, kept until the switch's next table (dropped with
        the rates in feed): the contributions of the reactive ingress rules to the aggregates, the table-0
        rules (with their signatures), the rules handled() looks at, the table-miss rate. Same filters and
        order as the loops of aggregates / policy_rules / handled / table_miss_rate did on every call, so
        their results are unchanged; with ~20 000 entries a call no longer walks every entry four times
        (live loop, 21.10.2026)."""
        p = self._prep_cache.get(sw)
        if p is not None:
            return p
        host_set = self._host_set
        ingress, table0, other = [], [], []
        miss = None
        for r, pr, br, new in self._rule_rates(sw):
            table, prio = int(r[9]), int(r[1])
            m = r[0] or {}
            if miss is None and table == 1 and prio == 0 and list(r[10] or ()) == TABLE_MISS_ACTIONS:
                miss = float(pr)
            if table == 0 and prio != 0 and m.get("eth_type", ETH_IPV4) == ETH_IPV4:
                table0.append((r, pr, br, rule_signature(sw, m, prio, r[10])))
            cookie = int(r[2])
            if not (prio == 0 or is_reactive(cookie) or m.get("eth_type") in (ETH_LLDP, ETH_ARP)):
                policy = cookie_kind(cookie) == KIND_POLICY
                other.append((pr, br, m, bool(r[10]), policy, None if policy else rule_signature(sw, m, prio, r[10])))
            if table != 1 or not is_reactive_ingress(r[2]):
                continue
            s_ip, d_ip = m.get("ipv4_src"), m.get("ipv4_dst")
            if not isinstance(s_ip, str) or not isinstance(d_ip, str):
                continue
            phys = self.port_node.get((sw, int(m["in_port"]))) if m.get("in_port") is not None else None
            src = self.ip2host.get(s_ip)
            spoofed = src is None or (phys in host_set and phys != src)
            if phys not in host_set:             # entered from another switch: not this switch's ingress
                phys = src if src in host_set else None
            if phys is None:
                continue
            dst = self.ip2host.get(d_ip)
            proto = PROTO.get(m.get("ip_proto"), "ip")
            dport = _dport_key(m.get("tcp_dst", m.get("udp_dst")))
            key = ("spoofed" if spoofed else src, phys, dst, proto, dport)
            ingress.append((key, phys, dst, proto, dport, spoofed, pr, br, new))
        p = self._prep_cache[sw] = dict(ingress=ingress, table0=table0, other=other, miss=miss)
        return p

    def table_miss_rate(self, sw: str) -> Optional[float]:
        """Packets/s counted by the table-miss entry of table 1 of switch sw (priority 0, output to the
        controller): every packet that no forwarding rule of the switch matched, including those the
        Packet-In rate limit of the switch then dropped. None if the entry is not in the switch's table."""
        return self._prep(sw)["miss"]

    def _port_rates(self, sw: str, t_from: Optional[float] = None, t_to: Optional[float] = None) -> Dict[int, Tuple[float, float, float, float]]:
        """port -> (rx pkt/s, rx B/s, tx pkt/s, tx B/s) between the port samples nearest t_from and t_to
        (default: the oldest and newest kept)."""
        q = self.ports.get(sw)
        if not q or len(q) < 2:
            return {}
        if t_from is None and t_to is None:
            t_from, t_to = self._window(sw)
        items = list(q)
        a = items[0] if t_from is None else min(items, key=lambda it: abs(it[0] - t_from))
        b = items[-1] if t_to is None else min(items, key=lambda it: abs(it[0] - t_to))
        if b[0] - a[0] < 0.05:
            a, b = items[0], items[-1]
        dt = b[0] - a[0]
        if dt <= 0:
            return {}
        out = {}
        for p, vb in b[1].items():
            va = a[1].get(p)
            if va is None:
                continue
            out[p] = tuple(max(0.0, (x - y) / dt) for x, y in zip(vb, va))
        return out

    # ------------------------------------------------------------ rules of table 0
    def _rule_fields(self, sw: str, m: Dict[str, Any]) -> Dict[str, Any]:
        """Match of an OpenFlow rule in the response module's fields (src, dst, proto, dport, in_port);
        fields it cannot express (source ports, MACs, addresses that are not hosts) are left out."""
        out: Dict[str, Any] = {}
        src, dst = m.get("ipv4_src"), m.get("ipv4_dst")
        if isinstance(src, str) and src in self.ip2host:
            out["src"] = self.ip2host[src]
        if isinstance(dst, str) and dst in self.ip2host:
            out["dst"] = self.ip2host[dst]
        if m.get("ip_proto") in PROTO:
            out["proto"] = PROTO[m["ip_proto"]]
        dp = m.get("tcp_dst", m.get("udp_dst"))
        if dp is not None:
            out["dport"] = int(dp)
        if m.get("in_port") is not None:
            node = self.port_node.get((sw, int(m["in_port"])))
            if node is not None:
                out["in_port"] = node
        return out

    @staticmethod
    def _action(actions: Sequence[str]) -> Tuple[str, bool, bool]:
        """(response-module action, ends the pipeline in table 0, sends packets out of a port) of an
        OpenFlow action list. A rule with an output and a goto copies the packets (mirror)."""
        acts = [str(a) for a in actions or []]
        if not acts:
            return "drop", True, False
        goto = any(a.startswith("goto:") for a in acts)
        out = any(a.startswith("output:") and a != "output:controller" for a in acts)
        if goto:
            return "allow", False, out
        return ("redirect" if out else "allow"), True, out

    def policy_rules(self) -> List[Dict[str, Any]]:
        """Rules of table 0 of every switch (with rates), approved or not; required rules missing. Rules of
        other ethertypes than IPv4 (LLDP, ARP, the IPv6 drop) are left out: the header space of the
        response module is IPv4, where such a rule would read as a wildcard (an IPv6 drop at priority 2
        would shadow every table-1 rule below it and count as a conflict of every meter)."""
        out: List[Dict[str, Any]] = []
        for sw in self.topo.switches:
            sigs = set()
            for r, pr, br, sig in self._prep(sw)["table0"]:
                m, prio = r[0] or {}, int(r[1])
                sigs.add(sig)
                action, terminal, output = self._action(r[10])
                out.append(dict(switch=sw, match=self._rule_fields(sw, m), of_match=m, priority=prio, action=action,
                                terminal=terminal, output=output, partial=bool(set(m) - EXPRESSIBLE),
                                out_ports=[int(x) for x in (r[11] or [])], pkt_rate=pr, byte_rate=br,
                                cookie=int(r[2]),
                                authorised=True if self.approved is None else sig in self.approved, missing=False))
            for sig in sorted(self.required or ()):
                try:
                    s_sw, m, prio, act = json.loads(sig)
                except (ValueError, TypeError):
                    continue
                if s_sw != sw or sig in sigs or int(prio) == 0 or m.get("eth_type", ETH_IPV4) != ETH_IPV4:
                    continue
                if sw not in self.tables:            # no flow table of this switch yet
                    continue
                out.append(dict(switch=sw, match=self._rule_fields(sw, m), of_match=m, priority=int(prio),
                                action="drop" if act == "drop" else "allow", terminal=act == "drop", output=False,
                                partial=bool(set(m) - EXPRESSIBLE), out_ports=[], pkt_rate=0.0, byte_rate=0.0,
                                cookie=0, authorised=False, missing=True))
        for i, r in enumerate(out):
            r["ctx_cookie"] = INSTALLED_COOKIE_BASE + i
        return out

    # ------------------------------------------------------------ aggregates
    def aggregates(self) -> List[Dict[str, Any]]:
        """Traffic aggregates of the reactive ingress rules (see the module docstring); ``new_flows`` and
        ``new_rate`` count the aggregate's rules installed within the rate window of its switch."""
        aggs: Dict[tuple, Dict[str, Any]] = {}
        for sw in self.topo.switches:
            span = self._span(sw)
            for key, phys, dst, proto, dport, spoofed, pr, br, new in self._prep(sw)["ingress"]:
                a = aggs.get(key)
                if a is None:
                    a = aggs[key] = dict(key=key, src=key[0], phys=phys, dst=dst, proto=proto, dport=dport,
                                         pkt_rate=0.0, byte_rate=0.0, flows=0, new_flows=0, new_rate=0.0,
                                         ingress=sw, spoofed=spoofed, residual=False, via=None, pseudo=False)
                a["pkt_rate"] += pr
                a["byte_rate"] += br
                a["flows"] += 1
                if new:
                    a["new_flows"] += 1
                    a["new_rate"] = a["new_flows"] / span
        return list(aggs.values())

    @staticmethod
    def fan_out(aggs: List[Dict[str, Any]]) -> Dict[str, int]:
        """Hosts -> number of distinct destination hosts of their aggregates with a new-entry rate of at
        least NEW_FLOW_RATE_MIN (the initiator of flow-table saturation fans out to several hosts; a host
        that only answers it has a fan-out of one)."""
        fan: Dict[str, set] = defaultdict(set)
        for a in aggs:
            if a.get("new_rate", 0.0) >= NEW_FLOW_RATE_MIN and a["dst"] is not None and not a.get("residual"):
                fan[a["phys"]].add(a["dst"])
        return {h: len(d) for h, d in fan.items()}

    def link_loads(self) -> Dict[Tuple[str, str], float]:
        """bit/s of every directed data link (u, v): tx of u's port towards v, or rx at the switch for
        host -> switch links."""
        out: Dict[Tuple[str, str], float] = {}
        rates = {sw: self._port_rates(sw) for sw in self.topo.switches}
        for (sw, p), node in self.port_node.items():
            r = rates.get(sw, {}).get(p)
            if r is None:
                continue
            out[(sw, node)] = 8.0 * r[3]
            if node in self.hosts:
                out[(node, sw)] = 8.0 * r[1]
        return out

    # ------------------------------------------------------------ suspicion
    def update_baseline(self, aggs: Optional[List[Dict[str, Any]]] = None) -> None:
        """Learn the normal packet rate and the normal new-entry rate of every aggregate (call on ticks
        outside attack episodes)."""
        if aggs is None:
            aggs, _ = self.snapshot_aggregates()
        t = self.t or 0.0
        alpha = 1.0 if self._baseline_t is None else 1.0 - math.exp(-max(0.0, t - self._baseline_t) / BASELINE_TAU_S)
        self._baseline_t = t
        seen = set()
        for a in aggs:
            k = a["key"]
            seen.add(k)
            for base, value in ((self.baseline, a["pkt_rate"]), (self.baseline_new, a.get("new_rate", 0.0))):
                b = base.get(k)
                base[k] = value if b is None else (1 - alpha) * b + alpha * value
        for base in (self.baseline, self.baseline_new):
            for k in list(base):
                if k not in seen:
                    base[k] *= (1 - alpha)

    def novelty(self, a: Dict[str, Any]) -> float:
        """Share of the aggregate's packet rate above its normal level: clip((rate - baseline) / rate)."""
        b = self.baseline.get(a["key"], 0.0)
        r = max(a["pkt_rate"], 1e-9)
        return float(np.clip((r - b) / r, 0.0, 1.0))

    def novelty_entries(self, a: Dict[str, Any]) -> float:
        """Share of the aggregate's new-entry rate above its normal level, the same rule on the entries the
        aggregate installs: clip((new_rate - baseline_new) / new_rate); 0 without new entries."""
        r = float(a.get("new_rate", 0.0))
        if r <= 0.0:
            return 0.0
        return float(np.clip((r - self.baseline_new.get(a["key"], 0.0)) / r, 0.0, 1.0))

    @staticmethod
    def relevance(a: Dict[str, Any], attack_class: Optional[str], victim: Optional[str]) -> float:
        """How well the aggregate fits the detected threat (class and victim of the detector): DDoS --
        towards the victim, spoofed sources or table-miss traffic; flow-table saturation -- table-miss
        traffic, or new entries at NEW_FLOW_RATE_MIN or more from a source that fans out to at least as
        many hosts as its destination does (``fan_out``: the attacker opens micro-flows towards several
        hosts, each victim only answers the attacker, so the answers hold as many entries but do not fit);
        control-plane flood -- table-miss traffic or spoofed sources; policy violation -- traffic of an
        unapproved rule. 1 if it fits, OTHER_RELEVANCE otherwise."""
        if a.get("pseudo") or a.get("via") is not None:
            return 1.0
        if attack_class == "DDoS":
            fits = a["residual"] or a["spoofed"] or victim is None or a["dst"] == victim
        elif attack_class == "FlowTableSaturation":
            fits = a["residual"] or (a.get("new_rate", 0.0) >= NEW_FLOW_RATE_MIN
                                     and a.get("fan_out", 0) >= a.get("dst_fan_out", 0))
        elif attack_class == "ControlPlaneFlood":
            fits = a["residual"] or a["spoofed"] or a["dst"] is None
        elif attack_class == "PolicyViolation":
            fits = False
        else:
            fits = True
        return 1.0 if fits else OTHER_RELEVANCE.get(attack_class, 1.0)

    def suspicion(self, a: Dict[str, Any], attack_class: Optional[str] = None, victim: Optional[str] = None,
                  model: str = "class") -> float:
        """Label-free suspicion of an aggregate: "novelty" (rate above its normal level, as in
        pipeline/response_adapter.py) or "class" (novelty times the relevance to the detected class and
        victim). For flow-table saturation the attack adds entries, not packets, so the novelty is the
        largest of the packet-rate novelty, the new-entry-rate novelty against the same baseline
        (``novelty_entries``) and the share of the aggregate's entries installed within the rate window,
        new_flows / flows. (ASSUMPTION; measured on the live series v2r: the burst kind adds about 130
        entries/s per target to pairs that exist in the background, packet novelty 0-0.66, and the entries
        live the idle timeout of 10 s against a window of 1.5 s, so the share alone is about 0.28 at the
        context, below the suspect threshold of 0.5, while the new-entry rate is tens of times its normal
        level.) Traffic of an unapproved rule: 1."""
        if a.get("pseudo"):
            return 1.0
        n = self.novelty(a)
        if model == "novelty":
            return n
        if attack_class == "FlowTableSaturation" and a.get("flows", 0) > 0:
            n = max(n, self.novelty_entries(a), float(a.get("new_flows", 0)) / float(a["flows"]))
        return n * self.relevance(a, attack_class, victim)

    # ------------------------------------------------------------ context
    def packet_in_rate(self, sw: str) -> Optional[float]:
        """Packet-In per second of a switch over the rate window."""
        q = self.pin.get(sw)
        if not q or len(q) < 2 or q[-1][0] <= q[0][0]:
            return None
        return max(0.0, (q[-1][1] - q[0][1]) / (q[-1][0] - q[0][0]))

    def handled(self) -> Dict[str, Tuple[float, float]]:
        """Packets and bytes per second that rules of a host's own switch other than reactive forwarding
        match on traffic from that host (its input port or its source address): rules of response policies
        (any action) and approved drops. Matched packets are dropped or metered there, so no reactive rule
        counts them; without this they would count as table-miss traffic of the host's port. Unapproved
        rules are counted as their own aggregates (_pseudo)."""
        out: Dict[str, List[float]] = defaultdict(lambda: [0.0, 0.0])
        for sw in self.topo.switches:
            by_port = {int(self.hosts[h]["port"]): h for h in self.hosts if self.hosts[h]["switch"] == sw}
            by_ip = {self.hosts[h]["ip"]: h for h in by_port.values()}
            for pr, br, m, has_actions, policy, sig in self._prep(sw)["other"]:
                if not policy:
                    approved = self.approved is not None and sig in self.approved
                    if not (approved and not has_actions):    # approved drop rules only
                        continue
                h = by_port.get(int(m["in_port"])) if m.get("in_port") is not None else None
                h = h or by_ip.get(m.get("ipv4_src"))
                if h is not None:
                    out[h][0] += pr
                    out[h][1] += br
        return {h: (v[0], v[1]) for h, v in out.items()}

    def _residuals(self, aggs: List[Dict[str, Any]], pseudo: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Table-miss traffic of the host ports, one aggregate with an unknown destination per port: what the
        port received minus what the rules of its switch explain (reactive aggregates, rules handling the
        host's traffic, traffic of unapproved rules), above MIN_RESIDUAL_PPS. The residuals of a switch are
        held to the switch's table-miss counter M_sw (``table_miss_rate``): if those above the floor add up
        to more than M_sw + MIN_RESIDUAL_PPS (the port and rule counters are not read at one instant), all of
        them are scaled by M_sw / sum and those under the floor are dropped -- packets no rule explains but
        that did not miss the tables (dropped by an approved ACL without a source field, counter lag) then
        cannot pass as a flood. Fallback for a switch whose table-miss entry is not seen (older recordings,
        other pipelines): a residual also has to exceed RESIDUAL_SHARE of the port's rate, as before."""
        handled = self.handled()
        by_switch: Dict[str, List[Tuple[str, float, float, float]]] = defaultdict(list)
        for h, info in self.hosts.items():
            sw, port = info["switch"], int(info["port"])
            t_from, t_to = self._window(sw)
            r = self._port_rates(sw, t_from, t_to).get(port)
            if r is None:
                continue
            rx_p, rx_b = r[0], r[1]
            hp, hb = handled.get(h, (0.0, 0.0))
            exp_p = hp + sum(a["pkt_rate"] for a in aggs + pseudo if a["phys"] == h)
            exp_b = hb + sum(a["byte_rate"] for a in aggs + pseudo if a["phys"] == h)
            by_switch[sw].append((h, rx_p, rx_p - exp_p, rx_b - exp_b))
        out = []
        for sw, items in by_switch.items():
            miss = self.table_miss_rate(sw)
            if miss is None:
                keep = [(h, rp, rb) for h, rx_p, rp, rb in items if rp > max(MIN_RESIDUAL_PPS, RESIDUAL_SHARE * rx_p)]
            else:
                above = [(h, rp, rb) for h, _, rp, rb in items if rp > MIN_RESIDUAL_PPS]
                total = sum(rp for _, rp, _ in above)
                scale = miss / total if total > miss + MIN_RESIDUAL_PPS else 1.0
                keep = [(h, rp * scale, rb * scale) for h, rp, rb in above if rp * scale > MIN_RESIDUAL_PPS]
            for h, res_p, res_b in keep:
                protos = defaultdict(float)
                for mm in self.misses.get(sw, []):
                    if len(mm) >= 3 and self.ip2host.get(str(mm[0])) == h:
                        protos["udp"] += float(mm[2])
                proto = max(protos, key=protos.get) if protos else "udp"
                key = (h, h, None, proto, None)
                out.append(dict(key=key, src=h, phys=h, dst=None, proto=proto, dport=None, pkt_rate=res_p,
                                byte_rate=max(res_b, 0.0), flows=0, new_flows=0, new_rate=0.0, ingress=sw,
                                spoofed=False, residual=True, via=None, pseudo=False))
        return out

    def _pseudo(self, rules: List[Dict[str, Any]], linked: Dict[int, float]) -> List[Dict[str, Any]]:
        """Traffic that an unapproved rule handles and no aggregate shows, one aggregate per rule, linked to
        the rule: what a drop rule removes (a blackhole), the copies a mirror sends to a port, the traffic
        of a rule whose match the header space cannot express (e.g. source ports; its own counters are the
        only exact measure), and the part of the traffic a rule passes or redirects in table 0 that no
        reactive aggregate explains (``linked``: packets/s of the aggregates linked to the rule) -- e.g.
        when attacker and server share the switch, the rule outputs the packets before any reactive
        rule sees them."""
        out = []
        for r in rules:
            if r["authorised"] or r["missing"] or r["pkt_rate"] <= 0:
                continue
            copy = r["output"] and not r["terminal"]
            rate, bytes_ = r["pkt_rate"], r["byte_rate"]
            if not (copy or r["action"] == "drop" or r["partial"]):
                extra = rate - linked.get(r["ctx_cookie"], 0.0)
                if not r["terminal"] and r["ctx_cookie"] in linked:
                    continue                       # passed on to table 1: the linked aggregates are its traffic
                if extra <= max(10.0, 0.1 * rate):
                    continue
                bytes_, rate = bytes_ * extra / rate, extra
            m, sw = r["match"], r["switch"]
            local = [h for h in self.hosts if self.hosts[h]["switch"] == sw]
            src, dst = m.get("src"), m.get("dst")
            phys = m.get("in_port") if m.get("in_port") in self.hosts else src
            known = phys in self.hosts
            if not known:
                phys = next((h for h in local if h != dst), None) or next(iter(self.hosts))
            if copy:                               # copies: from the switch to the port's host
                tap = next((self.port_node.get((sw, p)) for p in r["out_ports"]
                            if self.port_node.get((sw, p)) in self.hosts), None)
                dst = tap or dst
            if dst == phys:
                dst = None
            out.append(dict(key=("rule", r["ctx_cookie"]), src=src or phys, phys=phys, dst=dst,
                            proto=m.get("proto", "tcp"), dport=m.get("dport"), pkt_rate=rate, byte_rate=bytes_,
                            flows=0, new_flows=0, new_rate=0.0, ingress=self.hosts[phys]["switch"], spoofed=False,
                            residual=False, via=r["ctx_cookie"], pseudo=True, phys_known=known and not copy))
        return out

    def snapshot_aggregates(self) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """(aggregates with residual and rule traffic, table-0 rules) of the current state."""
        rules = self.policy_rules()
        aggs = self.aggregates()
        # An aggregate is the traffic of an unapproved rule (FlowAggregate.via_rule: removing the rule removes
        # it) when the approved policy would drop it: it matches an approved drop rule of the switch that the
        # unapproved rule overrides (a bypass above an ACL, an ACL whose action was changed) or an approved
        # drop rule that is missing (a deleted ACL), and no higher-priority approved rule lets it through.
        # The reverse direction of such TCP traffic belongs to the same connections and goes with it. Other
        # traffic that unapproved rules redirect, copy or drop is represented by the rule's own counters
        # (_pseudo).
        present = [r for r in rules if not r["missing"]]
        drops = [r for r in rules if r["action"] == "drop" and r["match"] and (r["authorised"] or r["missing"])]
        link = [r for r in rules if not r["authorised"] and r["match"] and not r["partial"]
                and (r["missing"] or r["action"] != "drop")]
        linked: Dict[int, float] = defaultdict(float)
        by_pair: Dict[tuple, List[Dict[str, Any]]] = defaultdict(list)
        for a in aggs:
            by_pair[(a["phys"], a["dst"], a["proto"])].append(a)
        for a in aggs:
            path = self._path(a)
            for r in link:
                if r["switch"] not in path:
                    continue
                i = path.index(r["switch"])
                in_port = path[i - 1] if i > 0 else None
                if not _matches(r["match"], a, in_port):
                    continue
                if not any(d["switch"] == r["switch"] and (d is r or d["priority"] <= r["priority"])
                           and _matches(d["match"], a, in_port) for d in drops):
                    continue                       # the approved policy would not drop it
                if any(q is not r and q["switch"] == r["switch"] and q["priority"] > r["priority"]
                       and q["authorised"] and q["match"] and _matches(q["match"], a, in_port) for q in present):
                    continue                       # an approved rule above it decides
                a["via"] = r["ctx_cookie"]
                linked[r["ctx_cookie"]] += a["pkt_rate"]
                break
        for a in aggs:
            # replies of the linked connections: from the service to the client's ephemeral ports
            if a["via"] is not None and a["proto"] == "tcp" and a["dst"] in self.hosts and a["dport"] is not None:
                for b in by_pair.get((a["dst"], a["phys"], "tcp"), []):
                    if b["via"] is None and b["dport"] is None:
                        b["via"] = a["via"]
        pseudo = self._pseudo(rules, linked)
        res = self._residuals(aggs, [x for x in pseudo if x["phys_known"]])
        fan = self.fan_out(aggs)
        for a in aggs + pseudo + res:
            a["fan_out"] = fan.get(a["phys"], 0)
            a["dst_fan_out"] = fan.get(a["dst"], 0) if a["dst"] is not None else 0
        return aggs + pseudo + res, rules

    def _path(self, a: Dict[str, Any]) -> List[str]:
        if a["dst"] is None or a["dst"] == a["phys"]:
            return [a["phys"], self.hosts[a["phys"]]["switch"]]
        try:
            return list(self.topo.path(a["phys"], a["dst"]))
        except Exception:      # noqa: BLE001 -- no path in the topology model: the ingress only
            return [a["phys"], self.hosts[a["phys"]]["switch"]]

    def context(self, risks: Dict[str, float], attack_class: str, victim: Optional[str] = None,
                tick: int = 0, episode: Optional[Dict[str, Any]] = None,
                suspicion_model: str = "class") -> Tuple[ResponseContext, List[Dict[str, Any]]]:
        """ResponseContext of the current state for a threat (risks per class, the class of maximal risk,
        the victim if known); also the aggregate records (with keys) for logging. ``episode`` (the
        attack_start event of the scenario log) adds the ground truth for scoring (label_aggregates);
        without it FlowAggregate.is_attack stays None."""
        aggs, rules = self.snapshot_aggregates()
        if episode is not None:
            label_aggregates(aggs, episode)
        flows: List[FlowAggregate] = []
        for a in aggs:
            path = self._path(a)
            a["suspicion"] = self.suspicion(a, attack_class, victim, suspicion_model)
            flows.append(FlowAggregate(
                src="spoofed" if a["spoofed"] else a["src"], dst=a["dst"], proto=a["proto"], dport=a["dport"],
                pkt_rate=float(a["pkt_rate"]), byte_rate=float(a["byte_rate"]), path=path,
                suspicion=float(a["suspicion"]), ingress_switch=a["ingress"], spoofed=bool(a["spoofed"]),
                is_attack=a.get("is_attack"), attack_class=a.get("attack_class"), flow_entries=int(a["flows"]),
                via_rule=a["via"]))
        installed = [Rule(switch=r["switch"], match=dict(r["match"]), action=r["action"], priority=r["priority"],
                          cookie=r["ctx_cookie"], origin="installed", authorised=bool(r["authorised"]),
                          note=("approved rule missing" if r["missing"] else
                                ("" if r["authorised"] else "not in the approved policy version")))
                     for r in rules]
        switches = {s: SwitchState(s, int(self.fill.get(s, (0, self.capacity))[1] or self.capacity),
                                   int(self.fill.get(s, (0, self.capacity))[0])) for s in self.topo.switches}
        loads = self.link_loads()
        links = []
        for (u, v, t, li) in self.topo.directed:
            if t is EdgeType.DATA:
                link = self.topo.links[li]
                links.append(LinkState(u, v, link.capacity_bps, float(loads.get((u, v), 0.0)), link.base_delay_ms))
        delay = {(l.u, l.v): l.base_delay_ms for l in links}
        lat = [sum(delay.get((x, y), 0.0) for x, y in zip(f.path[:-1], f.path[1:])) for f in flows if f.dst is not None]
        suspects = sorted({f.path[0] for f in flows if f.suspicion > 0.5 and f.path})
        legit = sum(f.bps * (1.0 - f.suspicion) for f in flows)
        ctx = ResponseContext(tick=int(tick), risks=dict(risks), attack_class=attack_class, victim=victim,
                              suspects=suspects, flows=flows, switches=switches, links=links,
                              installed_rules=installed, base_latency_ms=float(np.mean(lat)) if lat else 1.0,
                              legit_demand_bps=float(legit), topology=self.topo, policy_version=self.policy_version)
        return ctx, aggs


def _matches(match: Dict[str, Any], a: Dict[str, Any], in_port: Optional[str]) -> bool:
    for k, v in match.items():
        if k == "src":
            if a["spoofed"] or a["src"] != v:
                return False
        elif k == "dst":
            if a["dst"] != v:
                return False
        elif k == "proto":
            if a["proto"] != v:
                return False
        elif k == "dport":
            if a["dport"] != v:
                return False
        elif k == "in_port":
            if in_port != v:
                return False
    return True


# ------------------------------------------------------------------ ground truth
def label_aggregates(aggs: List[Dict[str, Any]], episode: Optional[Dict[str, Any]]) -> None:
    """is_attack / attack_class of every aggregate record from a scenario episode (attack_start event:
    class, attacker, victim, params); None = no attack: everything is legitimate. For scoring only.

    Attack traffic per kind (attack set v2, stand/mininet/attacks.py): table-miss traffic from the
    attackers' ports (floods beyond the Packet-In limit, ARP, unknown destinations) for DDoS, flow-table
    saturation and control-plane flood; DDoS: the attackers' traffic to the victim with the protocol and
    port of the kind, for reflection the requests to the reflectors and their answers to the victim;
    flow-table saturation: the attacker's traffic to its targets on pooled (changing) ports; policy
    violation: the traffic of the unapproved rules (linked or counted by the rule) and, for the exfiltration
    kinds, the attacker's connection to the service port; the server's answers are the attack only when
    they flow through an unapproved rule (linked, via_rule, or counted by the rule) -- the attacker's
    background traffic with the server is not (until 18.10.2026 every server -> attacker TCP aggregate on
    pooled ports was labelled, which kept the measured mitigation of a complete restore at about half)."""
    for a in aggs:
        a["is_attack"], a["attack_class"] = False, None
    if not episode:
        return
    cls = episode["class"]
    p = episode.get("params") or {}
    kind = p.get("kind") or p.get("subtype")
    atts = set(episode.get("attacker") or [])
    victim = episode.get("victim")
    proto_of = {"syn": "tcp", "syn_spoof": "tcp", "udp": "udp", "udp_fixed": "udp", "pulse": "udp", "icmp": "icmp",
                "http_flood": "tcp", "slow_http": "tcp"}
    port = p.get("dport", p.get("port"))
    for a in aggs:
        hit = False
        if a.get("via") is not None or a.get("pseudo"):
            hit = cls == "PolicyViolation"
        elif a["residual"]:
            hit = a["phys"] in atts and cls in ("DDoS", "FlowTableSaturation", "ControlPlaneFlood")
        elif cls == "DDoS":
            if kind == "reflection":
                refl = set(p.get("reflectors") or [])
                hit = (a["phys"] in atts and a["dst"] in refl and a["proto"] == "udp") or \
                      (a["src"] in refl and a["dst"] == victim and a["proto"] == "udp" and a["dport"] is None) or \
                      (a["phys"] == victim and a["dst"] in refl)
            else:
                want = proto_of.get(kind)
                hit = a["phys"] in atts and a["dst"] == victim and (want is None or a["proto"] == want) and \
                    (want == "icmp" or port is None or a["dport"] in (port, None))
                # the victim's answers to the attackers (SYN-ACK / RST, echo replies, HTTP responses) are
                # traffic of the attack too, not legitimate traffic
                hit = hit or (a["phys"] == victim and a["dst"] in atts and (want is None or a["proto"] == want))
        elif cls == "FlowTableSaturation":
            targets = set(p.get("targets") or ([victim] if victim else []))
            hit = a["phys"] in atts and a["dst"] in targets and a["dport"] is None
        elif cls == "PolicyViolation":
            server = p.get("server") or victim
            svc = p.get("port")
            if kind in ("acl_bypass", "rewrite_tunnel", "acl_tamper"):
                to_svc = p.get("via_port", svc) if kind == "rewrite_tunnel" else svc
                hit = a["phys"] in atts and a["dst"] == server and a["proto"] == "tcp" and a["dport"] == to_svc
        if hit:
            a["is_attack"], a["attack_class"] = True, cls
