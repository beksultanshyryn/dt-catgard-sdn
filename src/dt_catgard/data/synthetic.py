"""Synthetic SDN telemetry generator.

Purpose: run the whole DT-CATGARD pipeline without the testbed. The generator
simulates flow-level traffic on a topology (by default fig. 3.1) in 100 ms ticks
and emits raw telemetry messages in the schema of table 2.2, which then go
through the same digital twin as messages from the real collector.

How attacks look is derived from the mechanics of each attack (the table "what
deviates" of the note on the input tensor), not from any target metric:
  * DDoS -- SYN flood (with / without address spoofing), UDP flood, ICMP flood
    from 1-3 attackers to a victim; intensity on the edges of the path, victim's
    source entropy and failed handshakes; with spoofing also Packet-In and CPU;
  * flow-table saturation -- many new 5-tuples at moderate rate towards random
    destinations: TCAM grows, rule age falls, Flow-Mod grows;
  * control-plane flood -- packets to unknown destinations: every packet is a
    table miss; Packet-In, CPU, control-channel delay and telemetry lag grow;
  * policy violation (not defined in the text; ASSUMPTION) -- an unauthorised
    high-priority rule (ACL bypass to a protected server port with data
    exfiltration, or a redirect): priority conflicts, divergence from the
    approved policy version, path stretch, unusual outgoing byte rate.
Normal traffic is non-stationary (slow modulation, AR noise) and contains
operational events that are NOT attacks: backups, flash crowds, routine policy
updates, controller GC spikes and link degradations.

All parameters are a-priori assumptions (GeneratorCfg). Numbers obtained on
these data are not comparable with the tables of the dissertation.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..config import GeneratorCfg
from ..schema import CLASSES, EDGE_INDEX, N_EDGE_FEATURES, N_NODE_FEATURES, NODE_INDEX, EdgeType
from ..telemetry import TelemetryMessage
from ..topology import Topology

CLS = {c: i for i, c in enumerate(CLASSES)}
ATTACK_CLASSES = CLASSES[1:]
LOG2 = math.log(2.0)


@dataclass
class Episode:
    cls: str
    start: int          # first tick (inclusive)
    end: int            # last tick (exclusive)
    params: Dict


@dataclass
class Stream:
    """A traffic aggregate that is not part of the pair-level normal process
    (attack traffic or a normal operational event such as a backup)."""
    label: str                  # class name or "Normal" for operational events
    src: str                    # host the packets come from
    dst: Optional[str]          # destination host; None = unknown destinations (dropped at ingress)
    spoofed: bool               # random source addresses
    proto: str
    pkt_rate: float             # offered packets per second (after ramp)
    pkt_size: float             # bytes
    new_flow_frac: float        # share of packets that start a new flow (table miss)
    syn_frac: float             # share of packets that are TCP SYN
    fail_frac: float            # share of those SYNs that never complete
    cv2: float                  # squared coefficient of variation of inter-arrival times
    started: int                # tick
    reverse_rate: float = 0.0   # packets per second in the reverse direction (dst -> src)
    reverse_size: float = 0.0
    random_dst_addr: bool = False  # distinct destination address per packet (entropy)
    installs_rules: bool = True    # controller installs rules for its new flows


@dataclass
class SimRun:
    run_id: int
    seed: int
    n_ticks: int
    warmup_ticks: int
    messages: List[TelemetryMessage]
    labels: np.ndarray
    episodes: List[Episode]
    events: List[Dict]
    snapshots: Dict[int, Dict] = field(default_factory=dict)
    truth: Dict[str, np.ndarray] = field(default_factory=dict)


def _loguniform(rng: np.random.Generator, lo: float, hi: float) -> float:
    return float(math.exp(rng.uniform(math.log(lo), math.log(hi))))


def entropy_bits(counts: np.ndarray, singles: np.ndarray) -> np.ndarray:
    """Shannon entropy (bits) per row of a count matrix plus `singles` distinct
    addresses that contributed one packet each (spoofed / random addresses)."""
    counts = np.maximum(counts, 0.0)
    total = counts.sum(axis=1) + singles
    with np.errstate(divide="ignore", invalid="ignore"):
        clogc = np.where(counts > 0, counts * np.log(np.where(counts > 0, counts, 1.0)), 0.0).sum(axis=1)
        h = (np.log(np.where(total > 0, total, 1.0)) - clogc / np.where(total > 0, total, 1.0)) / LOG2
    return np.where(total > 0, np.maximum(h, 0.0), 0.0)


class SyntheticSDN:
    def __init__(self, topology: Topology, cfg: GeneratorCfg, tick_s: float = 0.1):
        self.topo = topology
        self.cfg = cfg
        self.dt = tick_s
        self._precompute()

    # ------------------------------------------------------------ structure
    def _precompute(self) -> None:
        t = self.topo
        self.hosts = t.hosts
        self.sw = t.switches
        self.H, self.S = len(self.hosts), len(self.sw)
        self.N, self.E = t.n_nodes, t.n_edges
        self.hidx = {h: i for i, h in enumerate(self.hosts)}
        self.sidx = {s: i for i, s in enumerate(self.sw)}
        self.host_node = np.array([t.index[h] for h in self.hosts])
        self.sw_node = np.array([t.index[s] for s in self.sw])
        self.ctrl_node = t.index[t.controller]
        pairs = [(i, j) for i in range(self.H) for j in range(self.H) if i != j]
        self.pairs = pairs
        P = len(pairs)
        self.P = P
        self.A_f = np.zeros((self.E, P))
        self.A_r = np.zeros((self.E, P))
        self.on = np.zeros((self.S, P))
        self.path_switches = []
        for p, (i, j) in enumerate(pairs):
            path = t.path(self.hosts[i], self.hosts[j])
            self.A_f[t.path_edges(path), p] = 1.0
            self.A_r[t.path_edges(path[::-1]), p] = 1.0
            sws = [n for n in path[1:-1]]
            self.path_switches.append(sws)
            for s in sws:
                self.on[self.sidx[s], p] = 1.0
        eye = np.eye(self.H)
        self.src_oh = eye[[i for i, _ in pairs]]
        self.dst_oh = eye[[j for _, j in pairs]]
        self.involve = self.src_oh + self.dst_oh
        self.host_sw = np.array([self.sidx[t.attached_switch(h)] for h in self.hosts])
        self.cap = np.array([t.link_of_edge(e).capacity_bps for e in range(self.E)])
        self.base_delay = np.array([t.link_of_edge(e).base_delay_ms for e in range(self.E)])
        self.is_data = np.array([ty is EdgeType.DATA for ty in t.edge_types])
        self.edge_src = t.edge_index()[0]
        self.egress = [np.array([e for e in range(self.E) if self.is_data[e] and self.edge_src[e] == t.index[s]])
                       for s in self.sw]
        self.ctrl_up = np.array([t.edge(s, t.controller) for s in self.sw])
        self.ctrl_down = np.array([t.edge(t.controller, s) for s in self.sw])
        self.degree = t.degree()
        self.betweenness = t.betweenness()
        self.servers = [h for h in self.hosts[-2:]]           # ASSUMPTION: last two hosts are servers (h5, h6)
        self.clients = [h for h in self.hosts if h not in self.servers]
        self.mean_path_switches = float(np.mean([len(s) for s in self.path_switches]))

    def _stream_path(self, src: str, dst: Optional[str]) -> Tuple[List[int], List[int], List[str]]:
        """Directed edges forward/backward and switches traversed by a stream."""
        t = self.topo
        if dst is None:  # dropped at the ingress switch after the table miss
            sw = t.attached_switch(src)
            return [t.edge(src, sw)], [], [sw]
        path = t.path(src, dst)
        return t.path_edges(path), t.path_edges(path[::-1]), list(path[1:-1])

    # ------------------------------------------------------------ schedule
    def _schedule(self, rng: np.random.Generator, n_ticks: int, warm: int) -> List[Episode]:
        c = self.cfg
        episodes: List[Episode] = []
        tick = warm + int(rng.uniform(*c.normal_gap_s) / self.dt)
        cycle: List[str] = []
        while tick < n_ticks - int(5 / self.dt):
            if not cycle:
                cycle = list(rng.permutation(ATTACK_CLASSES))
            cls = cycle.pop()
            dur = int(rng.uniform(*c.attack_duration_s) / self.dt)
            end = min(tick + dur, n_ticks)
            episodes.append(Episode(cls, tick, end, self._attack_params(rng, cls)))
            tick = end + int(rng.uniform(*c.normal_gap_s) / self.dt)
        return episodes

    def _attack_params(self, rng: np.random.Generator, cls: str) -> Dict:
        ramp = float(rng.uniform(2.0, 5.0))
        if cls == "DDoS":
            k = int(rng.choice([1, 2, 3], p=[0.5, 0.3, 0.2]))
            attackers = list(rng.choice(self.clients, size=k, replace=False))
            if rng.random() < 0.8:
                victim = str(rng.choice(self.servers))
            else:
                victim = str(rng.choice([h for h in self.clients if h not in attackers] or self.servers))
            subtype = str(rng.choice(["syn_spoof", "syn", "udp", "icmp"], p=[0.4, 0.2, 0.25, 0.15]))
            size = {"syn_spoof": 60.0, "syn": 60.0, "udp": float(rng.uniform(64, 1024)),
                    "icmp": float(rng.uniform(64, 512))}[subtype]
            return dict(attackers=attackers, victim=victim, subtype=subtype,
                        rate=[_loguniform(rng, 3e3, 4e4) for _ in attackers], size=size, ramp=ramp)
        if cls == "FlowTableSaturation":
            return dict(attacker=str(rng.choice(self.clients)), new_flows=_loguniform(rng, 300.0, 3000.0),
                        tcp_share=float(rng.uniform(0.1, 0.4)), size=float(rng.uniform(64, 200)), ramp=ramp)
        if cls == "ControlPlaneFlood":
            return dict(attacker=str(rng.choice(self.clients)), rate=_loguniform(rng, 800.0, 1e4),
                        spoofed=bool(rng.random() < 0.5), size=float(rng.uniform(64, 128)), ramp=ramp)
        # PolicyViolation
        subtype = str(rng.choice(["acl_bypass", "redirect"]))
        attacker = str(rng.choice(self.clients))
        server = str(rng.choice(self.servers))
        if subtype == "redirect":
            victim_pair = (str(rng.choice([h for h in self.clients if h != attacker])), server)
        else:
            victim_pair = (attacker, server)
        return dict(subtype=subtype, attacker=attacker, server=server, victim_pair=victim_pair,
                    switch=self.topo.attached_switch(server), unauthorised=int(rng.integers(1, 4)),
                    conflicts=int(rng.integers(1, 3)), fwd_rate=_loguniform(rng, 20.0, 200.0),
                    exfil_rate=_loguniform(rng, 200.0, 3000.0), stretch=float(rng.uniform(0.3, 1.0)),
                    mirror_share=float(rng.uniform(0.3, 1.0)), ramp=min(ramp, 2.0))

    def _schedule_events(self, rng: np.random.Generator, n_ticks: int) -> List[Dict]:
        """Normal operational events (not attacks). ASSUMPTION: rates and magnitudes."""
        events: List[Dict] = []
        duration_s = n_ticks * self.dt
        specs = {  # name: (mean interval s, duration range s)
            "backup": (600.0, (30.0, 90.0)),
            "flash_crowd": (500.0, (30.0, 90.0)),
            "policy_update": (300.0, (1.0, 3.0)),
            "gc_spike": (240.0, (1.0, 2.0)),
            "link_degradation": (600.0, (30.0, 120.0)),
        }
        for name, (interval, (dlo, dhi)) in specs.items():
            t = rng.exponential(interval)
            while t < duration_s:
                start = int(t / self.dt)
                end = min(n_ticks, start + int(rng.uniform(dlo, dhi) / self.dt))
                ev = dict(name=name, start=start, end=end)
                if name == "backup":
                    ev.update(src=str(rng.choice(self.clients)), dst=str(rng.choice(self.servers)),
                              rate=_loguniform(rng, 1500.0, 7000.0))
                elif name == "flash_crowd":
                    ev.update(server=str(rng.choice(self.servers)), boost=float(rng.uniform(2.0, 4.0)))
                elif name == "policy_update":
                    ev.update(divergence=float(rng.uniform(0.1, 0.4)), flow_mods=int(rng.integers(10, 40)))
                elif name == "gc_spike":
                    ev.update(cpu=float(rng.uniform(15.0, 30.0)))
                else:
                    link = int(rng.choice([i for i, l in enumerate(self.topo.links) if l.type is EdgeType.DATA]))
                    ev.update(link=link, extra_ms=float(rng.uniform(2.0, 10.0)))
                events.append(ev)
                t += rng.exponential(interval)
        return events

    # ----------------------------------------------------------------- run
    def run(self, run_id: int, seed: int, n_ticks: Optional[int] = None,
            snapshot_every: int = 20) -> SimRun:
        c, dt = self.cfg, self.dt
        rng = np.random.default_rng(seed)
        n_ticks = int(n_ticks or c.ticks_per_run)
        warm = int(c.warmup_s / dt)
        H, S, P, E, N = self.H, self.S, self.P, self.E, self.N

        # ---- per-run traffic parameters (a-priori ranges, table 2.4 where available)
        lam_total = float(rng.uniform(*c.flows_per_s))
        mean_dur = float(rng.uniform(*c.mean_flow_duration_s))
        base_w = np.array([3.0 if (self.hosts[j] in self.servers and self.hosts[i] in self.clients) else
                           1.0 if (self.hosts[i] in self.servers and self.hosts[j] in self.servers) else
                           0.7 if self.hosts[i] in self.servers else 0.5 for i, j in self.pairs])
        w = rng.dirichlet(base_w * 4.0)
        r_flow = np.exp(rng.normal(math.log(4.0), 0.5, P))          # packets/s per active flow
        bpp_f = rng.uniform(120.0, 450.0, P)                        # request direction
        bpp_r = np.where([self.hosts[j] in self.servers for _, j in self.pairs],
                         rng.uniform(700.0, 1400.0, P), rng.uniform(150.0, 900.0, P))
        rev = rng.uniform(0.6, 1.0, P)
        tcp_share = rng.uniform(0.75, 0.95, P)
        period = rng.uniform(600.0, 1200.0)
        phase = rng.uniform(0, 2 * math.pi)
        policy_rules = rng.integers(10, 31, S).astype(float)        # approved non-reactive rules

        episodes = self._schedule(rng, n_ticks, warm)
        events = self._schedule_events(rng, n_ticks)
        labels = np.zeros(n_ticks, dtype=np.int64)
        for ep in episodes:
            labels[ep.start:ep.end] = CLS[ep.cls]

        # ---- state; the run starts close to the stationary regime of the flow process
        # (the warm-up is still excluded from the data set, as in section 3.1)
        a = rng.poisson(lam_total * w * mean_dur).astype(float)
        age = np.where(a > 0, mean_dur, 0.0)
        idle_pool = 2.0 * (self.on @ (lam_total * w)) * c.idle_timeout_s
        atk_rules = np.zeros(S)
        atk_age = np.zeros(S)
        backlog = 0.0
        frac_proc = 1.0
        ar = 0.0
        stream_started: Dict[Tuple, int] = {}
        messages: List[TelemetryMessage] = []
        snapshots: Dict[int, Dict] = {}
        truth = {k: np.zeros(n_ticks) for k in ("ctrl_delay_ms", "packet_in", "tcam_max", "msg_delay_ms")}
        seq = 0
        cap_msgs = c.controller_capacity_msgs
        queue_limit = 0.5 * cap_msgs        # ASSUMPTION: Packet-In queue limit (0.5 s of work)
        decay = math.exp(-dt / c.idle_timeout_s)
        p_end = min(1.0, dt / mean_dur)

        for t in range(n_ticks):
            active_eps = [ep for ep in episodes if ep.start <= t < ep.end]
            active_evs = [ev for ev in events if ev["start"] <= t < ev["end"]]

            # ---------------- normal pair-level process
            ar = 0.995 * ar + rng.normal(0.0, 0.01)
            mod = max(0.2, 1.0 + 0.25 * math.sin(2 * math.pi * t * dt / period + phase) + ar)
            boost = np.ones(P)
            for ev in active_evs:
                if ev["name"] == "flash_crowd":
                    boost *= np.where(self.dst_oh[:, self.hidx[ev["server"]]] > 0, ev["boost"], 1.0)
            lam = lam_total * w * mod * boost
            n_new = rng.poisson(lam * dt).astype(float)
            ended = rng.binomial(a.astype(np.int64), p_end).astype(float)
            survivors = a - ended
            a = survivors + n_new
            age = np.where(a > 0, survivors * (age + dt) / np.maximum(a, 1.0), 0.0)
            burst = rng.gamma(4.0, 0.25, P)
            pk_f = rng.poisson(a * r_flow * dt * burst).astype(float)
            pk_r = rng.poisson(a * r_flow * rev * dt * burst).astype(float)
            by_f = pk_f * bpp_f
            by_r = pk_r * bpp_r
            syn = rng.binomial(n_new.astype(np.int64), tcp_share).astype(float)
            fail = rng.binomial(syn.astype(np.int64), 0.02).astype(float)

            # ---------------- streams: attacks and operational events
            streams: List[Stream] = []
            pv_effects = []
            for ep in active_eps:
                ramp = min(1.0, (t - ep.start + 1) * dt / ep.params["ramp"])
                streams.extend(self._attack_streams(ep, ramp, t, stream_started, rng))
                if ep.cls == "PolicyViolation":
                    pv_effects.append(ep.params)
            for ev in active_evs:
                if ev["name"] == "backup":
                    key = ("backup", ev["start"])
                    stream_started.setdefault(key, t)
                    streams.append(Stream("Normal", ev["src"], ev["dst"], False, "tcp", ev["rate"], 1400.0,
                                          0.0, 0.0, 0.0, 0.5, stream_started[key],
                                          reverse_rate=0.5 * ev["rate"], reverse_size=60.0))

            # ---------------- accumulate per-edge / per-node quantities
            pk_e = self.A_f @ pk_f + self.A_r @ pk_r
            by_e = self.A_f @ by_f + self.A_r @ by_r
            fl_e = (self.A_f + self.A_r) @ a
            agesum_e = (self.A_f + self.A_r) @ (a * age)
            cumpk_e = self.A_f @ (a * r_flow * age) + self.A_r @ (a * r_flow * rev * age)
            cumby_e = self.A_f @ (a * r_flow * age * bpp_f) + self.A_r @ (a * r_flow * rev * age * bpp_r)
            cv2sum_e = pk_e * 1.5                       # ASSUMPTION: bursty TCP traffic, cv^2 ~ 1.5
            stretch_extra = np.zeros(E)

            sw_src = (self.on * pk_f) @ self.src_oh + (self.on * pk_r) @ self.dst_oh   # (S,H)
            sw_dst = (self.on * pk_f) @ self.dst_oh + (self.on * pk_r) @ self.src_oh
            h_in = (self.dst_oh * pk_f[:, None]).T @ self.src_oh + (self.src_oh * pk_r[:, None]).T @ self.dst_oh
            h_out = (self.src_oh * pk_f[:, None]).T @ self.dst_oh + (self.dst_oh * pk_r[:, None]).T @ self.src_oh
            sw_src_single = np.zeros(S)
            sw_dst_single = np.zeros(S)
            h_src_single = np.zeros(H)
            h_dst_single = np.zeros(H)
            new_sw = self.on @ n_new
            obs_sw = self.on @ a
            syn_sw = self.on @ syn
            fail_sw = self.on @ fail
            new_h = self.involve.T @ n_new
            obs_h = self.involve.T @ a
            syn_h = self.involve.T @ syn
            fail_h = self.involve.T @ fail
            # Packet-In: first packet of each direction of a new flow at the ingress switch
            pin_sw = np.zeros(S)
            np.add.at(pin_sw, self.host_sw[[i for i, _ in self.pairs]], n_new)
            np.add.at(pin_sw, self.host_sw[[j for _, j in self.pairs]], n_new * (pk_r > 0))
            rules_req_attack = np.zeros(S)
            pin_no_install = 0.0                         # table misses that never lead to a Flow-Mod

            for st in streams:
                fwd, bwd, sws = self._stream_path(st.src, st.dst)
                pk = rng.poisson(st.pkt_rate * dt) if st.pkt_rate * dt < 1e6 else st.pkt_rate * dt
                pk = float(pk)
                by = pk * st.pkt_size
                newf = pk * st.new_flow_frac
                pk_e[fwd] += pk
                by_e[fwd] += by
                cv2sum_e[fwd] += pk * st.cv2
                flows_here = max(newf, 1.0)
                fl_e[fwd] += flows_here
                stream_age = (t - st.started) * dt
                if st.new_flow_frac < 0.5:      # long-lived aggregate
                    agesum_e[fwd] += stream_age
                    cumpk_e[fwd] += st.pkt_rate * stream_age
                    cumby_e[fwd] += st.pkt_rate * stream_age * st.pkt_size
                else:                           # micro-flows of one or two packets
                    cumpk_e[fwd] += newf * 1.5
                    cumby_e[fwd] += newf * 1.5 * st.pkt_size
                if st.reverse_rate > 0 and bwd:
                    rpk = float(rng.poisson(st.reverse_rate * dt))
                    pk_e[bwd] += rpk
                    by_e[bwd] += rpk * st.reverse_size
                    cv2sum_e[bwd] += rpk * st.cv2
                    fl_e[bwd] += 1.0
                    agesum_e[bwd] += stream_age
                    cumpk_e[bwd] += st.reverse_rate * stream_age
                    cumby_e[bwd] += st.reverse_rate * stream_age * st.reverse_size
                si = self.hidx[st.src]
                di = self.hidx[st.dst] if st.dst is not None else None
                sw_idx = [self.sidx[s] for s in sws]
                # source / destination address distributions
                if st.spoofed:
                    sw_src_single[sw_idx] += pk
                    if di is not None:
                        h_src_single[di] += pk
                else:
                    sw_src[sw_idx, si] += pk
                    if di is not None:
                        h_in[di, si] += pk
                if st.random_dst_addr or di is None:
                    sw_dst_single[sw_idx] += pk
                    h_dst_single[si] += pk
                else:
                    sw_dst[sw_idx, di] += pk
                    h_out[si, di] += pk
                # flows, handshakes
                syn_n = pk * st.syn_frac
                fail_n = syn_n * st.fail_frac
                new_sw[sw_idx] += newf
                obs_sw[sw_idx] += flows_here
                syn_sw[sw_idx] += syn_n
                fail_sw[sw_idx] += fail_n
                for hi in (si,) if di is None else (si, di):
                    new_h[hi] += newf
                    obs_h[hi] += flows_here
                    syn_h[hi] += syn_n
                    fail_h[hi] += fail_n
                # table misses and rules
                ingress = self.sidx[self.topo.attached_switch(st.src)]
                pin_sw[ingress] += newf
                if not st.installs_rules:
                    pin_no_install += newf
                elif st.label != "Normal":
                    rules_req_attack[sw_idx] += newf

            for pv in pv_effects:
                if pv["subtype"] == "redirect":
                    src, dst = pv["victim_pair"]
                    path = self.topo.path(src, dst)
                    for e in self.topo.path_edges(path) + self.topo.path_edges(path[::-1]):
                        stretch_extra[e] += pv["stretch"]

            # ---------------- flow tables (TCAM); rules are installed for the share of
            # table misses the controller managed to process in the previous tick
            normal_rules = 2.0 * (self.on @ a)
            idle_pool = idle_pool * decay + 2.0 * (self.on @ ended)
            free = np.maximum(0.0, c.tcam_capacity - normal_rules - idle_pool - atk_rules - policy_rules)
            created_atk = np.minimum(rules_req_attack * frac_proc, free)
            prev_atk = atk_rules * decay
            atk_rules = prev_atk + created_atk
            atk_age = np.where(atk_rules > 0, prev_atk * (atk_age + dt) / np.maximum(atk_rules, 1e-9), 0.0)
            unauth = np.zeros(S)
            conflicts = np.zeros(S)
            for pv in pv_effects:
                k = self.sidx[pv["switch"]]
                unauth[k] += pv["unauthorised"]
                conflicts[k] += pv["conflicts"]
            total_rules = np.minimum(c.tcam_capacity, normal_rules + idle_pool + atk_rules + policy_rules + unauth)
            tcam = total_rules / c.tcam_capacity
            # ASSUMPTION: on a full table no rule can be installed, so the second packet of
            # a micro-flow misses again and produces another Packet-In
            full = tcam >= 0.999
            if full.any():
                extra_miss = np.where(full, rules_req_attack * 0.5, 0.0)
                pin_sw = pin_sw + extra_miss
                pin_no_install += float(extra_miss.sum())

            # ---------------- controller (Packet-In queue, CPU)
            offered = pin_sw.sum()
            capacity_tick = cap_msgs * dt
            work = backlog + offered
            processed = min(work, capacity_tick)
            backlog = min(queue_limit, work - processed)
            frac_proc = processed / work if work > 0 else 1.0
            ctrl_delay_ms = 1000.0 * backlog / cap_msgs
            install_share = 1.0 - min(1.0, pin_no_install / offered) if offered > 0 else 1.0
            flow_mod = processed * install_share * self.mean_path_switches
            for ev in active_evs:
                if ev["name"] == "policy_update":
                    flow_mod += ev["flow_mods"] * S * dt
            util = processed / capacity_tick
            cpu = 6.0 + 88.0 * util + rng.normal(0.0, 1.5)
            if backlog > 0:
                cpu = max(cpu, 93.0 + rng.normal(0.0, 2.0))
            for ev in active_evs:
                if ev["name"] == "gc_spike":
                    cpu += ev["cpu"]
            cpu = float(np.clip(cpu, 0.0, 100.0))
            mem = 18.0 + 0.0004 * total_rules.sum() + 0.004 * backlog + rng.normal(0.0, 0.4)

            # ---------------- rule age of reactive (flow) rules; ASSUMPTION: the long-lived
            # approved policy rules are not included, otherwise the mean would trend with run time
            normal_rule_age = np.where(normal_rules + idle_pool > 0,
                                       ((self.on @ (a * age)) * 2.0 + idle_pool * (mean_dur + c.idle_timeout_s / 2.0))
                                       / np.maximum(normal_rules + idle_pool, 1e-9), 0.0)
            rule_age = (normal_rule_age * (normal_rules + idle_pool) + atk_age * atk_rules) / \
                np.maximum(normal_rules + idle_pool + atk_rules, 1e-9)

            # ---------------- links: capacity, drops, queueing
            offered_bps = by_e * 8.0 / dt
            over = np.where(offered_bps > self.cap, self.cap / np.maximum(offered_bps, 1e-9), 1.0)
            drops_e = np.where(self.is_data, pk_e * (1.0 - over), 0.0) / dt
            pk_meas = pk_e * over
            by_meas = by_e * over
            rho = np.minimum(offered_bps / self.cap, 5.0)
            avg_size = np.where(pk_e > 0, by_e / np.maximum(pk_e, 1e-9), 500.0)
            service_ms = avg_size * 8.0 / self.cap * 1000.0
            qlen = np.where(rho < 0.999, rho / np.maximum(1.0 - rho, 1e-3), 1000.0)
            qlen = np.minimum(qlen, 1000.0)
            delay_res = qlen * service_ms
            for ev in active_evs:
                if ev["name"] == "link_degradation":
                    link = self.topo.links[ev["link"]]
                    delay_res[self.topo.edge(link.u, link.v)] += ev["extra_ms"]
                    delay_res[self.topo.edge(link.v, link.u)] += ev["extra_ms"]

            # ---------------- assemble raw values (N,16) and (E,9)
            nv = np.full((N, N_NODE_FEATURES), np.nan)
            ev_ = np.full((E, N_EDGE_FEATURES), np.nan)
            ni, ei = NODE_INDEX, EDGE_INDEX
            # distribution features: switches and hosts
            hs_src = entropy_bits(sw_src, sw_src_single)
            hs_dst = entropy_bits(sw_dst, sw_dst_single)
            hh_src = entropy_bits(h_in, h_src_single)
            hh_dst = entropy_bits(h_out, h_dst_single)
            nv[self.sw_node, ni["src_entropy"]] = hs_src
            nv[self.sw_node, ni["dst_entropy"]] = hs_dst
            nv[self.host_node, ni["src_entropy"]] = hh_src
            nv[self.host_node, ni["dst_entropy"]] = hh_dst
            nv[self.sw_node, ni["new_flow_share"]] = np.where(obs_sw > 0, np.minimum(1.0, new_sw / np.maximum(obs_sw, 1e-9)), 0.0)
            nv[self.host_node, ni["new_flow_share"]] = np.where(obs_h > 0, np.minimum(1.0, new_h / np.maximum(obs_h, 1e-9)), 0.0)
            nv[self.sw_node, ni["failed_handshake_share"]] = np.where(syn_sw > 0, fail_sw / np.maximum(syn_sw, 1e-9), 0.0)
            nv[self.host_node, ni["failed_handshake_share"]] = np.where(syn_h > 0, fail_h / np.maximum(syn_h, 1e-9), 0.0)
            # controller
            nv[self.ctrl_node, ni["packet_in_rate"]] = pin_sw.sum() / dt
            nv[self.ctrl_node, ni["flow_mod_rate"]] = flow_mod / dt
            nv[self.ctrl_node, ni["cpu_util"]] = cpu
            nv[self.ctrl_node, ni["mem_util"]] = float(np.clip(mem, 0.0, 100.0))
            # switches
            nv[self.sw_node, ni["queue_occupancy"]] = [qlen[eg].max() if len(eg) else 0.0 for eg in self.egress]
            nv[self.sw_node, ni["buffer_overflows"]] = [drops_e[eg].sum() if len(eg) else 0.0 for eg in self.egress]
            nv[self.sw_node, ni["tcam_util"]] = tcam
            # topology (exact)
            nv[:, ni["degree"]] = self.degree
            nv[:, ni["betweenness"]] = self.betweenness
            # policy
            divergence = unauth / (policy_rules + unauth)
            for ev in active_evs:
                if ev["name"] == "policy_update":
                    divergence = np.maximum(divergence, ev["divergence"] * (rng.random(S) < 0.8))
            nv[self.sw_node, ni["rule_age"]] = rule_age
            nv[self.sw_node, ni["priority_conflicts"]] = conflicts + (rng.random(S) < 0.0005)
            nv[self.sw_node, ni["version_divergence"]] = divergence
            # data edges
            d = self.is_data
            fl_safe = np.maximum(fl_e, 1e-9)
            rate = pk_meas / dt
            ev_[d, ei["flow_duration"]] = np.where(fl_e > 0, agesum_e / fl_safe, 0.0)[d]
            ev_[d, ei["packets_per_flow"]] = np.where(fl_e > 0, cumpk_e / fl_safe, 0.0)[d]
            ev_[d, ei["bytes_per_flow"]] = np.where(fl_e > 0, cumby_e / fl_safe, 0.0)[d]
            ev_[d, ei["packet_rate"]] = rate[d]
            ev_[d, ei["byte_rate"]] = (by_meas / dt)[d]
            iat = 1.0 / np.maximum(rate, 1.0)
            cv2 = np.where(pk_e > 0, cv2sum_e / np.maximum(pk_e, 1e-9), 1.0)
            ev_[d, ei["iat_mean"]] = iat[d]
            ev_[d, ei["iat_var"]] = (iat ** 2 * cv2)[d]
            ev_[d, ei["path_stretch"]] = (1.0 + stretch_extra)[d]
            ev_[d, ei["delay_residual"]] = delay_res[d]
            # control edges: OpenFlow messages and control-channel delay
            rules_sw = total_rules
            up_msgs = pin_sw / dt + 10.0
            down_msgs = (flow_mod / dt) * (pin_sw / max(pin_sw.sum(), 1e-9)) + processed / dt * (pin_sw / max(pin_sw.sum(), 1e-9)) + 10.0
            ev_[self.ctrl_up, ei["packet_rate"]] = up_msgs
            ev_[self.ctrl_up, ei["byte_rate"]] = pin_sw / dt * 128.0 + 10.0 * (200.0 + 96.0 * rules_sw)
            ev_[self.ctrl_down, ei["packet_rate"]] = down_msgs
            ev_[self.ctrl_down, ei["byte_rate"]] = down_msgs * 100.0
            ev_[self.ctrl_up, ei["delay_residual"]] = ctrl_delay_ms
            ev_[self.ctrl_down, ei["delay_residual"]] = ctrl_delay_ms

            # ---------------- measurement noise and missing cells
            noise_n = np.exp(rng.normal(0.0, c.measurement_noise, nv.shape))
            noise_e = np.exp(rng.normal(0.0, c.measurement_noise, ev_.shape))
            exact = np.zeros(N_NODE_FEATURES, dtype=bool)
            exact[[ni["degree"], ni["betweenness"], ni["priority_conflicts"], ni["version_divergence"]]] = True
            entropy_like = [ni["src_entropy"], ni["dst_entropy"], ni["new_flow_share"], ni["failed_handshake_share"],
                            ni["cpu_util"], ni["mem_util"]]
            noise_n[:, exact] = 1.0
            noise_n[:, entropy_like] = 1.0
            nv = nv * noise_n
            nv[:, ni["src_entropy"]] += rng.normal(0.0, 0.02, N)
            nv[:, ni["dst_entropy"]] += rng.normal(0.0, 0.02, N)
            ev_ = ev_ * noise_e
            ev_[:, ei["delay_residual"]] += rng.normal(0.0, 0.05, E)
            nv[rng.random(nv.shape) < 0.002] = np.nan
            ev_[rng.random(ev_.shape) < 0.002] = np.nan

            # ---------------- message timing (PTP timestamp, delay through the controller)
            msg_delay_ms = 2.0 + rng.exponential(1.0) + ctrl_delay_ms
            skew_ms = rng.normal(0.0, 0.15)
            if rng.random() < c.skew_prob:
                skew_ms = float(rng.choice([-1, 1]) * rng.uniform(1.5, 5.0))
            ts = (t + 1) * dt + skew_ms / 1000.0
            if rng.random() >= c.loss_prob:
                messages.append(TelemetryMessage(seq=seq, tick=t, timestamp=ts,
                                                 received_at=(t + 1) * dt + msg_delay_ms / 1000.0,
                                                 node_values=nv.astype(np.float32),
                                                 edge_values=ev_.astype(np.float32)))
            seq += 1
            truth["ctrl_delay_ms"][t] = ctrl_delay_ms
            truth["packet_in"][t] = pin_sw.sum() / dt
            truth["tcam_max"][t] = tcam.max()
            truth["msg_delay_ms"][t] = msg_delay_ms

            if snapshot_every and t >= warm and t % snapshot_every == 0:
                snapshots[t] = self._snapshot(t, labels[t], active_eps, streams, pk_f, pk_r, by_f, by_r, n_new,
                                              offered_bps, total_rules, unauth, policy_rules)

        return SimRun(run_id=run_id, seed=seed, n_ticks=n_ticks, warmup_ticks=warm, messages=messages,
                      labels=labels, episodes=episodes, events=events, snapshots=snapshots, truth=truth)

    # ----------------------------------------------------------- attacks
    def _attack_streams(self, ep: Episode, ramp: float, t: int, started: Dict, rng) -> List[Stream]:
        p = ep.params
        out: List[Stream] = []

        def begun(key) -> int:
            started.setdefault((ep.start,) + key, t)
            return started[(ep.start,) + key]

        if ep.cls == "DDoS":
            sub = p["subtype"]
            for att, rate in zip(p["attackers"], p["rate"]):
                spoof = sub == "syn_spoof"
                syn = 1.0 if sub in ("syn", "syn_spoof") else 0.0
                out.append(Stream("DDoS", att, p["victim"], spoof, "tcp" if syn else sub, rate * ramp, p["size"],
                                  new_flow_frac=1.0 if spoof else 0.0, syn_frac=syn, fail_frac=1.0, cv2=0.05,
                                  started=begun((att,)),
                                  reverse_rate=(rate * ramp * 0.3 if sub == "syn" else 0.0), reverse_size=60.0))
        elif ep.cls == "FlowTableSaturation":
            dsts = [h for h in self.hosts if h != p["attacker"]]
            per = p["new_flows"] * ramp * 1.5 / len(dsts)
            for d in dsts:
                out.append(Stream("FlowTableSaturation", p["attacker"], d, False, "udp", per, p["size"],
                                  new_flow_frac=1.0 / 1.5, syn_frac=p["tcp_share"], fail_frac=0.9, cv2=0.3,
                                  started=begun((d,))))
        elif ep.cls == "ControlPlaneFlood":
            out.append(Stream("ControlPlaneFlood", p["attacker"], None, p["spoofed"], "udp", p["rate"] * ramp,
                              p["size"], new_flow_frac=1.0, syn_frac=0.0, fail_frac=0.0, cv2=0.1,
                              started=begun(("cp",)), random_dst_addr=True, installs_rules=False))
        elif ep.cls == "PolicyViolation":
            if p["subtype"] == "acl_bypass":
                out.append(Stream("PolicyViolation", p["attacker"], p["server"], False, "tcp", p["fwd_rate"] * ramp,
                                  80.0, new_flow_frac=0.0, syn_frac=0.0, fail_frac=0.0, cv2=1.0,
                                  started=begun(("bypass",)), reverse_rate=p["exfil_rate"] * ramp,
                                  reverse_size=1400.0))
            else:  # redirect: a copy of the victim pair's traffic is mirrored to the attacker
                src, dst = p["victim_pair"]
                out.append(Stream("PolicyViolation", dst, p["attacker"], False, "tcp",
                                  p["exfil_rate"] * p["mirror_share"] * ramp, 900.0, new_flow_frac=0.0,
                                  syn_frac=0.0, fail_frac=0.0, cv2=1.5, started=begun(("mirror",))))
        return out

    # ---------------------------------------------------------- snapshots
    def _snapshot(self, t, label, eps, streams, pk_f, pk_r, by_f, by_r, n_new, link_bps, rules, unauth,
                  policy_rules) -> Dict:
        """Traffic state for building response contexts (simulation ground truth included).

        new_flows_per_s is what the twin sees in the flow tables (rules created per second
        by the aggregate); policy_rule marks traffic that exists only because of an
        installed (unauthorised) rule of a policy-violation episode."""
        dt = self.dt
        aggs = []
        for p, (i, j) in enumerate(self.pairs):
            if pk_f[p] + pk_r[p] <= 0:
                continue
            aggs.append(dict(src=self.hosts[i], dst=self.hosts[j], proto="tcp", dport=None,
                             pkt_rate=float(pk_f[p] / dt), byte_rate=float(by_f[p] / dt),
                             new_flows_per_s=float(n_new[p] / dt), policy_rule=False,
                             is_attack=False, attack_class=None, spoofed=False))
            aggs.append(dict(src=self.hosts[j], dst=self.hosts[i], proto="tcp", dport=None,
                             pkt_rate=float(pk_r[p] / dt), byte_rate=float(by_r[p] / dt),
                             new_flows_per_s=float(n_new[p] / dt), policy_rule=False,
                             is_attack=False, attack_class=None, spoofed=False))
        for st in streams:
            aggs.append(dict(src=st.src, dst=st.dst, proto=st.proto, dport=None, pkt_rate=float(st.pkt_rate),
                             byte_rate=float(st.pkt_rate * st.pkt_size),
                             new_flows_per_s=float(st.pkt_rate * st.new_flow_frac) if st.installs_rules else 0.0,
                             policy_rule=st.label == "PolicyViolation", is_attack=st.label != "Normal",
                             attack_class=None if st.label == "Normal" else st.label, spoofed=st.spoofed))
            if st.reverse_rate > 0:
                aggs.append(dict(src=st.dst, dst=st.src, proto=st.proto, dport=None, pkt_rate=float(st.reverse_rate),
                                 byte_rate=float(st.reverse_rate * st.reverse_size), new_flows_per_s=0.0,
                                 policy_rule=st.label == "PolicyViolation", is_attack=st.label != "Normal",
                                 attack_class=None if st.label == "Normal" else st.label, spoofed=False))
        return dict(tick=t, label=int(label), episodes=[dict(cls=e.cls, start=e.start, end=e.end, params=e.params)
                                                          for e in eps],
                    aggregates=aggs, link_bps=link_bps.tolist(), rules=rules.tolist(),
                    unauthorised=unauth.tolist(), policy_rules=policy_rules.tolist())
