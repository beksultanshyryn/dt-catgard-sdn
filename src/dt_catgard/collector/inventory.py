"""Deterministic addressing and port numbering of the testbed.

The same functions are used by the Mininet builder (stand/mininet/topo.py) and
as a fallback by the feature collector, so host names, IPv4/MAC addresses and
switch port numbers agree on both sides without any discovery.

Inventory JSON (written by ``stand/mininet/topo.py --export-inventory`` and read
by the Ryu application through ``DTCG_INVENTORY``)::

    {
      "format": "dtcg-inventory-1",
      "topology": "fig3_1",
      "controller": "c0",
      "tcam_capacity": 4000,
      "switches": {"s1": {"dpid": 1, "ports": {"1": "h1", "2": "h2", "3": "s2"}}, ...},
      "hosts": {"h1": {"ip": "10.0.0.1", "mac": "00:00:00:00:00:01",
                       "switch": "s1", "port": 1}, ...},
      "links": [{"src": "s1", "src_port": 3, "dst": "s2", "dst_port": 3,
                 "bw_mbps": 1000.0, "delay_ms": 1.0}, ...],
      "paths": {"s1": {"s2": ["s1", "s2"], "s3": ["s1", "s3"]}, ...}
    }

``links`` lists switch-switch data links once (src < dst in topology order),
in the same shape as the LLDP links of a snapshot. ``paths`` gives the switch path
of every ordered pair of switches as the model routes it (``model_paths``).
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Tuple

from ..config import GeneratorCfg
from ..schema import EdgeType, Role
from ..topology import Topology

INVENTORY_FORMAT = "dtcg-inventory-1"


def default_tcam_capacity() -> int:
    """Flow-table limit per switch, read from the configuration (GeneratorCfg.tcam_capacity,
    itself an ASSUMPTION of the implementation: the dissertation gives no value)."""
    return int(GeneratorCfg().tcam_capacity)

_TRAILING_DIGITS = re.compile(r"(\d+)$")


def trailing_number(name: str) -> Optional[int]:
    m = _TRAILING_DIGITS.search(name)
    return int(m.group(1)) if m else None


def switch_dpid(name: str) -> int:
    """Datapath id of a switch: the number in its name ("s12" -> 12), as Mininet does by default."""
    n = trailing_number(name)
    if n is None:
        raise ValueError(f"switch name {name!r} has no trailing number")
    return n


def host_address(index: int) -> Tuple[str, str]:
    """IPv4 and MAC of host number ``index`` (1-based).

    ASSUMPTION: one IPv4 subnet 10.0.0.0/16; h1..h250 -> 10.0.0.1..10.0.0.250,
    h251 -> 10.0.1.1, ... (avoids .0 and .255); MAC = index in the low 24 bits.
    """
    if index < 1:
        raise ValueError("host index starts at 1")
    hi, lo = divmod(index - 1, 250)
    if hi > 255:
        raise ValueError("too many hosts for the 10.0.0.0/16 scheme")
    ip = f"10.0.{hi}.{lo + 1}"
    mac = "00:00:00:%02x:%02x:%02x" % ((index >> 16) & 0xFF, (index >> 8) & 0xFF, index & 0xFF)
    return ip, mac


HOST_PREFIX_LEN = 16


def host_addresses(topology: Topology) -> Dict[str, Tuple[str, str]]:
    """name -> (ipv4, mac) for every host of the topology."""
    out: Dict[str, Tuple[str, str]] = {}
    used = set()
    for pos, name in enumerate(topology.hosts, start=1):
        idx = trailing_number(name) or pos
        if idx in used:  # non-standard names: fall back to the position
            idx = pos + 10_000
        used.add(idx)
        out[name] = host_address(idx)
    return out


def assign_ports(topology: Topology) -> Dict[str, Dict[str, int]]:
    """ports[switch][neighbour] = OpenFlow port number.

    Ports of a switch are numbered 1, 2, ... in the order in which its data links
    appear in ``topology.links`` (fig. 3.1: s1 -> h1:1, h2:2, s2:3). Control links
    are not ports (the controller is reached over the management network).
    """
    ports: Dict[str, Dict[str, int]] = {s: {} for s in topology.switches}
    for link in topology.links:
        if link.type is not EdgeType.DATA:
            continue
        for a, b in ((link.u, link.v), (link.v, link.u)):
            if topology.role_of(a) is Role.SWITCH:
                if b in ports[a]:
                    raise ValueError(f"parallel links {a}-{b} are not supported")
                ports[a][b] = len(ports[a]) + 1
    return ports


PROTECTED_PORTS = (22, 3306, 5432)   # ssh, database services of the approved segmentation policy


def default_protected(topology: Topology) -> List[Dict[str, Any]]:
    """Protected services of the approved segmentation policy (attack set v2): on up to three switches,
    counted from the last host backwards, the last host of the switch offers one service (TCP 22, 3306,
    5432 in that order), reachable only from the other host(s) of the same switch listed in allow_from
    (one host); every other host is blocked by an approved ACL drop at that switch. In fig. 3.1: h6:22
    (from h5), h4:3306 (from h3), h2:5432 (from h1)."""
    hosts = topology.hosts
    if len(hosts) < 2:
        return []
    out: List[Dict[str, Any]] = []
    used_sw = set()
    for h in reversed(hosts):
        sw = topology.attached_switch(h)
        if sw in used_sw:
            continue
        mates = [x for x in hosts if x != h and topology.attached_switch(x) == sw]
        if not mates:
            continue
        used_sw.add(sw)
        out.append({"host": h, "tcp_dst": PROTECTED_PORTS[len(out)], "allow_from": mates[-1:]})
        if len(out) == len(PROTECTED_PORTS):
            break
    return out


def model_paths(topology: Topology) -> Dict[str, Dict[str, List[str]]]:
    """Switch path of every ordered pair of switches as the twin and the synthetic generator route a
    flow (Topology.path): between switches with hosts, the switches of the path between their first
    hosts; otherwise the path between the switches themselves. With equal-cost paths (the two cores
    of the scaled topologies) Topology.path spreads the pairs over the cores; the Ryu app routes along
    these paths, so that the testbed carries traffic where the model expects it (before 16.10.2026 it
    took the first switch in name order, and in scaled_10x50 the core s2 carried nothing)."""
    first_host: Dict[str, str] = {}
    for h in topology.hosts:
        first_host.setdefault(topology.attached_switch(h), h)
    out: Dict[str, Dict[str, List[str]]] = {}
    for a in topology.switches:
        row = out[a] = {}
        for b in topology.switches:
            if a == b:
                continue
            if a in first_host and b in first_host:
                row[b] = list(topology.path(first_host[a], first_host[b])[1:-1])
            else:
                row[b] = list(topology.path(a, b))
    return out


def build_inventory(topology: Topology, tcam_capacity: Optional[int] = None,
                    protected: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    if tcam_capacity is None:
        tcam_capacity = default_tcam_capacity()
    ports = assign_ports(topology)
    addrs = host_addresses(topology)
    switches = {
        s: {"dpid": switch_dpid(s), "ports": {str(p): nb for nb, p in sorted(ports[s].items(), key=lambda kv: kv[1])}}
        for s in topology.switches
    }
    hosts: Dict[str, Any] = {}
    for h in topology.hosts:
        sw = topology.attached_switch(h)
        ip, mac = addrs[h]
        hosts[h] = {"ip": ip, "mac": mac, "switch": sw, "port": ports[sw][h]}
    links: List[Dict[str, Any]] = []
    for link in topology.links:
        if link.type is not EdgeType.DATA:
            continue
        if topology.role_of(link.u) is Role.SWITCH and topology.role_of(link.v) is Role.SWITCH:
            a, b = sorted((link.u, link.v), key=lambda n: topology.index[n])
            links.append({"src": a, "src_port": ports[a][b], "dst": b, "dst_port": ports[b][a],
                          "bw_mbps": link.capacity_bps / 1e6, "delay_ms": link.base_delay_ms})
    return {
        "format": INVENTORY_FORMAT,
        "topology": topology.name,
        "controller": topology.controller,
        "tcam_capacity": int(tcam_capacity),
        "switches": switches,
        "hosts": hosts,
        "links": links,
        "protected": default_protected(topology) if protected is None else protected,
        "paths": model_paths(topology),
    }


def save_inventory(inventory: Dict[str, Any], path: str) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(inventory, fh, indent=1, sort_keys=True)


def load_inventory(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        inv = json.load(fh)
    if inv.get("format") != INVENTORY_FORMAT:
        raise ValueError(f"{path}: not a {INVENTORY_FORMAT} file")
    return inv


def topology_from_args(name: str, n_switches: Optional[int] = None, n_hosts: Optional[int] = None) -> Topology:
    """Topology by CLI name: "fig3_1", "scaled" (with n_switches and n_hosts) or "scaled_SxH"
    (the name used by dt_catgard.data.build.make_topology and by the data set metadata)."""
    if name == "fig3_1":
        return Topology.fig3_1()
    if name == "scaled":
        if not n_switches or not n_hosts:
            raise ValueError("--topology scaled needs --switches and --hosts")
        return Topology.scaled(int(n_switches), int(n_hosts))
    if name.startswith("scaled_"):
        s, h = name[len("scaled_"):].split("x")
        return Topology.scaled(int(s), int(h))
    raise ValueError(f"unknown topology {name!r} (fig3_1 | scaled | scaled_SxH)")
