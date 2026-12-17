"""SDN topology held by the digital twin (section 2.2).

G_t = (V_t, E_t, X_t, Z_t): V -- switches, hosts and controller end points;
E -- observed communication (data) and control channels. Every undirected link
is represented by two directed edges, so the graph of fig. 3.1 (Ryu, s1-s3,
h1-h6: 8 data links, 3 control links) has N = 10 nodes and E = 22 edges.

The node order is fixed by the twin: controller, switches, hosts. The model sees
only positions, never names.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import networkx as nx
import numpy as np

from .schema import EdgeType, Role


@dataclass(frozen=True)
class Node:
    name: str
    role: Role


@dataclass(frozen=True)
class Link:
    u: str
    v: str
    type: EdgeType
    capacity_bps: float
    base_delay_ms: float


@dataclass
class Topology:
    name: str
    nodes: List[Node]
    links: List[Link]
    version: int = 0
    _cache: dict = field(default_factory=dict, repr=False)

    # ------------------------------------------------------------------ basics
    def __post_init__(self) -> None:
        order = {Role.CONTROLLER: 0, Role.SWITCH: 1, Role.HOST: 2}
        self.nodes = sorted(self.nodes, key=lambda n: (order[n.role], _natural_key(n.name)))
        self.index: Dict[str, int] = {n.name: i for i, n in enumerate(self.nodes)}
        for link in self.links:
            if link.u not in self.index or link.v not in self.index:
                raise ValueError(f"link {link} refers to an unknown node")
        directed: List[Tuple[str, str, EdgeType, int]] = []
        for li, link in enumerate(self.links):
            directed.append((link.u, link.v, link.type, li))
            directed.append((link.v, link.u, link.type, li))
        self.directed = directed
        self.edge_pos: Dict[Tuple[str, str], int] = {(u, v): e for e, (u, v, _, _) in enumerate(directed)}

    @property
    def n_nodes(self) -> int:
        return len(self.nodes)

    @property
    def n_edges(self) -> int:
        return len(self.directed)

    @property
    def node_names(self) -> List[str]:
        return [n.name for n in self.nodes]

    @property
    def roles(self) -> List[Role]:
        return [n.role for n in self.nodes]

    @property
    def edge_types(self) -> List[EdgeType]:
        return [t for (_, _, t, _) in self.directed]

    def names(self, role: Role) -> List[str]:
        return [n.name for n in self.nodes if n.role is role]

    @property
    def controller(self) -> Optional[str]:
        c = self.names(Role.CONTROLLER)
        return c[0] if c else None

    @property
    def switches(self) -> List[str]:
        return self.names(Role.SWITCH)

    @property
    def hosts(self) -> List[str]:
        return self.names(Role.HOST)

    def role_of(self, name: str) -> Role:
        return self.nodes[self.index[name]].role

    def edge_index(self) -> np.ndarray:
        """(2, E) array of directed edges: row 0 -- source, row 1 -- target."""
        if "edge_index" not in self._cache:
            src = [self.index[u] for (u, _, _, _) in self.directed]
            dst = [self.index[v] for (_, v, _, _) in self.directed]
            self._cache["edge_index"] = np.array([src, dst], dtype=np.int64)
        return self._cache["edge_index"]

    def link_of_edge(self, e: int) -> Link:
        return self.links[self.directed[e][3]]

    def edge(self, u: str, v: str) -> int:
        return self.edge_pos[(u, v)]

    # ------------------------------------------------------------- data plane
    def data_graph(self) -> nx.Graph:
        if "data_graph" not in self._cache:
            g = nx.Graph()
            g.add_nodes_from(n.name for n in self.nodes if n.role is not Role.CONTROLLER)
            for link in self.links:
                if link.type is EdgeType.DATA:
                    g.add_edge(link.u, link.v)
            self._cache["data_graph"] = g
        return self._cache["data_graph"]

    def attached_switch(self, host: str) -> str:
        for nb in self.data_graph().neighbors(host):
            if self.role_of(nb) is Role.SWITCH:
                return nb
        raise ValueError(f"host {host} is not attached to a switch")

    def path(self, src: str, dst: str) -> List[str]:
        """Shortest data-plane path (deterministic tie-break) as a list of node names."""
        key = ("path", src, dst)
        if key not in self._cache:
            self._cache[key] = nx.shortest_path(self.data_graph(), src, dst)
        return self._cache[key]

    def path_edges(self, path: Sequence[str]) -> List[int]:
        return [self.edge(a, b) for a, b in zip(path[:-1], path[1:])]

    def control_edge(self, switch: str, to_controller: bool = True) -> int:
        c = self.controller
        return self.edge(switch, c) if to_controller else self.edge(c, switch)

    def degree(self) -> np.ndarray:
        deg = np.zeros(self.n_nodes)
        for link in self.links:
            deg[self.index[link.u]] += 1
            deg[self.index[link.v]] += 1
        return deg

    def betweenness(self) -> np.ndarray:
        """Normalised betweenness in the data-plane graph (controller: 0, not applicable)."""
        if "betweenness" not in self._cache:
            bc = nx.betweenness_centrality(self.data_graph(), normalized=True)
            out = np.zeros(self.n_nodes)
            for name, value in bc.items():
                out[self.index[name]] = value
            self._cache["betweenness"] = out
        return self._cache["betweenness"]

    # ---------------------------------------------------------------- factory
    @classmethod
    def fig3_1(cls, host_bps: float = 1e8, core_bps: float = 1e9, control_bps: float = 1e8) -> "Topology":
        """Topology of fig. 3.1: Ryu controller, chain s1-s2-s3, two hosts per switch.

        ASSUMPTION: capacities and delays are not given in the text (host links
        100 Mbit/s and core links 1 Gbit/s, as is usual for Mininet TCLink setups);
        they are used by the synthetic generator and by the analytic evaluation of
        policies.
        """
        nodes = [Node("c0", Role.CONTROLLER)]
        nodes += [Node(f"s{i}", Role.SWITCH) for i in (1, 2, 3)]
        nodes += [Node(f"h{i}", Role.HOST) for i in range(1, 7)]
        links = [
            Link("h1", "s1", EdgeType.DATA, host_bps, 0.5),
            Link("h2", "s1", EdgeType.DATA, host_bps, 0.5),
            Link("h3", "s2", EdgeType.DATA, host_bps, 0.5),
            Link("h4", "s2", EdgeType.DATA, host_bps, 0.5),
            Link("h5", "s3", EdgeType.DATA, host_bps, 0.5),
            Link("h6", "s3", EdgeType.DATA, host_bps, 0.5),
            Link("s1", "s2", EdgeType.DATA, core_bps, 1.0),
            Link("s2", "s3", EdgeType.DATA, core_bps, 1.0),
            Link("c0", "s1", EdgeType.CONTROL, control_bps, 0.2),
            Link("c0", "s2", EdgeType.CONTROL, control_bps, 0.2),
            Link("c0", "s3", EdgeType.CONTROL, control_bps, 0.2),
        ]
        return cls("fig3_1", nodes, links)

    @classmethod
    def scaled(cls, n_switches: int, n_hosts: int, host_bps: float = 1e9, core_bps: float = 1e10,
               control_bps: float = 1e8) -> "Topology":
        """Scaled topology for table 2.4 (10/25/50/100 switches, 50/150/300/600 hosts).

        The text gives only the numbers of switches and hosts. ASSUMPTION: two-tier
        layout -- core switches (20 %, at least 2) in a ring, every edge switch
        dual-homed to two cores, hosts spread round-robin over edge switches, one
        controller with a control link to every switch. N = 1 + S + H (61 ... 701).
        """
        if n_switches < 3:
            raise ValueError("need at least 3 switches")
        n_core = max(2, int(round(0.2 * n_switches)))
        cores = [f"s{i}" for i in range(1, n_core + 1)]
        edges = [f"s{i}" for i in range(n_core + 1, n_switches + 1)]
        nodes = [Node("c0", Role.CONTROLLER)]
        nodes += [Node(s, Role.SWITCH) for s in cores + edges]
        nodes += [Node(f"h{i}", Role.HOST) for i in range(1, n_hosts + 1)]
        links: List[Link] = []
        for i in range(n_core):  # ring of cores (a single link if there are two)
            j = (i + 1) % n_core
            if n_core == 2 and i == 1:
                break
            links.append(Link(cores[i], cores[j], EdgeType.DATA, core_bps, 1.0))
        for k, s in enumerate(edges):
            links.append(Link(s, cores[k % n_core], EdgeType.DATA, core_bps, 1.0))
            links.append(Link(s, cores[(k + 1) % n_core], EdgeType.DATA, core_bps, 1.0))
        attach = edges if edges else cores
        for h in range(1, n_hosts + 1):
            links.append(Link(f"h{h}", attach[(h - 1) % len(attach)], EdgeType.DATA, host_bps, 0.5))
        for s in cores + edges:
            links.append(Link("c0", s, EdgeType.CONTROL, control_bps, 0.2))
        return cls(f"scaled_{n_switches}x{n_hosts}", nodes, links)


SCALES = ((10, 50), (25, 150), (50, 300), (100, 600))  # table 2.4


def _natural_key(name: str):
    head = name.rstrip("0123456789")
    tail = name[len(head):]
    return (head, int(tail) if tail else -1)
