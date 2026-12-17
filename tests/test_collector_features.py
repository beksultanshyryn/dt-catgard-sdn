"""Feature computation of the stand collector from hand-made snapshots (fig. 3.1 topology)."""
import math

import numpy as np
import pytest

from dt_catgard.collector.features import (FeatureCollector, count_priority_conflicts, entropy_bits,
                                           entropy_with_tail, matches_overlap)
from dt_catgard.collector.inventory import assign_ports, build_inventory, host_addresses
from dt_catgard.collector.snapshot import (KIND_BASELINE, ControllerStats, FlowStat, LinkObs, PolicyState,
                                           PortStat, Snapshot, SwitchStats, TableStat, make_cookie,
                                           reactive_cookie, rule_signature)
from dt_catgard.config import GeneratorCfg
from dt_catgard.schema import EDGE_INDEX as EI
from dt_catgard.schema import NODE_INDEX as NI
from dt_catgard.topology import Topology

TOPO = Topology.fig3_1()


def approx(x, abs=None):
    # timestamps are absolute epoch seconds (~1.7e9), so 0.1 s differences carry ~1e-6 relative error
    return pytest.approx(x, rel=1e-5, abs=1e-9 if abs is None else abs)

IP = {h: ip for h, (ip, _) in host_addresses(TOPO).items()}
PORT = assign_ports(TOPO)          # s1: h1 1, h2 2, s2 3; s2: h3 1, h4 2, s1 3, s3 4; s3: h5 1, h6 2, s2 3
BASE = make_cookie(KIND_BASELINE)
GRID0 = 17_000_000_000             # absolute grid index of the first snapshot (k * 0.1 s)


def tcp_rule(src, dst, in_port, out_port, pkts, dur, sport=40000, dport=80, ingress=True, n=1, prio=10):
    return FlowStat(match={"in_port": in_port, "eth_type": 2048, "ipv4_src": IP.get(src, src),
                           "ipv4_dst": IP.get(dst, dst), "ip_proto": 6, "tcp_src": sport, "tcp_dst": dport},
                    priority=prio, cookie=reactive_cookie(n, ingress), packet_count=pkts, byte_count=pkts * 100,
                    duration_sec=int(dur), duration_nsec=int(round((dur - int(dur)) * 1e9)),
                    idle_timeout=10, actions=[f"output:{out_port}"], out_ports=[out_port])


def table_miss():
    return FlowStat(match={}, priority=0, cookie=BASE, actions=["output:controller"])


def switch(name, flows=(), ports=None, pin=0, fm=0, rtt=0.5, active=None, max_entries=None, **kw):
    flows = [table_miss()] + list(flows)
    return SwitchStats(name=name, dpid=int(name[1:]), packet_in=pin, packet_in_bytes=pin * 100, flow_mod=fm,
                       flow_mod_bytes=fm * 80, echo_rtt_ms=rtt,
                       table=TableStat(active_count=len(flows) if active is None else active, max_entries=max_entries),
                       ports=ports, flows=flows, **kw)


def snap(k, switches, seq=None, cpu=10.0, mem=5.0, links=None, policy=None, dt=0.1):
    return Snapshot(seq=k if seq is None else seq, tick=GRID0 + k, timestamp=(GRID0 + k) * dt, interval_s=dt,
                    controller=ControllerStats(cpu_percent=cpu, mem_percent=mem), switches=switches,
                    links=links, policy=policy)


def all_switches(k, extra=None):
    extra = extra or {}
    return [extra.get(s, switch(s)) for s in TOPO.switches]


def node(m, name, feat):
    return m.node_values[TOPO.index[name], NI[feat]]


def edge(m, u, v, feat):
    return m.edge_values[TOPO.edge(u, v), EI[feat]]


# ------------------------------------------------------------------ entropy
def test_entropy_example_96_4():
    assert entropy_bits([96, 4]) == approx(0.2423, abs=1e-3)   # ≈ 0.24 bit


@pytest.mark.parametrize("k", [1, 2, 5, 16, 100])
def test_entropy_uniform_is_log2_k(k):
    assert entropy_bits([7.0] * k) == approx(math.log2(k))


def test_entropy_empty_and_tail():
    assert entropy_bits([]) == 0.0 and entropy_bits([0, 0]) == 0.0
    # 4 explicit equal addresses + 4 tail addresses with the same total -> log2 8
    assert entropy_with_tail([5, 5, 5, 5], [4, 20]) == approx(3.0)


def test_entropy_features_from_rule_deltas():
    fc = FeatureCollector(TOPO)
    # two flows towards h6 observed at s3 (in from s2, port 3 -> out to h6, port 2)
    def s3(p1, p2):
        return switch("s3", [tcp_rule("h1", "h6", 3, 2, p1, 2.0, n=1, ingress=False),
                             tcp_rule("h3", "h6", 3, 2, p2, 2.0, n=2, ingress=False)])
    fc.update(snap(0, all_switches(0, {"s3": s3(100, 100)})))
    m = fc.update(snap(1, all_switches(1, {"s3": s3(196, 104)})))   # deltas 96 and 4
    assert node(m, "s3", "src_entropy") == approx(0.2423, abs=1e-3)
    assert node(m, "s3", "dst_entropy") == approx(0.0)
    assert node(m, "h6", "src_entropy") == approx(0.2423, abs=1e-3)   # flows with ipv4_dst = h6
    assert node(m, "h6", "dst_entropy") == approx(0.0)                # h6 sends nothing
    assert node(m, "h5", "src_entropy") == 0.0
    # uniform over 4 sources -> 2 bits
    fc = FeatureCollector(TOPO)
    rules0 = [tcp_rule(h, "h6", 3, 2, 10, 1.0, n=i, ingress=False) for i, h in enumerate(["h1", "h2", "h3", "h4"])]
    rules1 = [tcp_rule(h, "h6", 3, 2, 30, 1.1, n=i, ingress=False) for i, h in enumerate(["h1", "h2", "h3", "h4"])]
    fc.update(snap(0, all_switches(0, {"s3": switch("s3", rules0)})))
    m = fc.update(snap(1, all_switches(1, {"s3": switch("s3", rules1)})))
    assert node(m, "s3", "src_entropy") == approx(2.0)


def test_table_misses_enter_entropy_and_new_flows():
    fc = FeatureCollector(TOPO)
    fc.update(snap(0, all_switches(0)))
    misses = [["10.0.0.1", f"10.0.9.{i}", 1] for i in range(1, 9)]       # 8 unknown destinations
    m = fc.update(snap(1, all_switches(1, {"s1": switch("s1", misses=misses)})))
    assert node(m, "s1", "dst_entropy") == approx(3.0)
    assert node(m, "s1", "src_entropy") == approx(0.0)
    assert node(m, "s1", "new_flow_share") == approx(1.0)
    assert node(m, "h1", "dst_entropy") == approx(3.0)


# ---------------------------------------------------------------- new flows
def test_new_flow_share():
    fc = FeatureCollector(TOPO)
    a0 = tcp_rule("h1", "h3", 1, 3, 50, 5.0, n=1)
    b0 = tcp_rule("h2", "h3", 2, 3, 50, 5.0, n=2, sport=40001)
    fc.update(snap(0, all_switches(0, {"s1": switch("s1", [a0, b0])})))
    a1 = tcp_rule("h1", "h3", 1, 3, 60, 5.1, n=1)                       # packets this tick
    b1 = tcp_rule("h2", "h3", 2, 3, 50, 5.1, n=2, sport=40001)          # idle: not observed
    c1 = tcp_rule("h1", "h4", 1, 3, 3, 0.05, n=3, sport=40002)          # new
    d1 = tcp_rule("h2", "h4", 2, 3, 0, 0.01, n=4, sport=40003)          # new, first packet via controller
    m = fc.update(snap(1, all_switches(1, {"s1": switch("s1", [a1, b1, c1, d1])})))
    assert node(m, "s1", "new_flow_share") == approx(2 / 3)
    assert node(m, "h1", "new_flow_share") == approx(1 / 2)
    assert node(m, "h2", "new_flow_share") == approx(1.0)
    assert node(m, "h5", "new_flow_share") == 0.0                       # no flows -> 0


# --------------------------------------------------------- failed handshake
def test_failed_handshake_approximation():
    fc = FeatureCollector(TOPO, handshake_window_s=1.0)
    fc.update(snap(0, all_switches(0)))
    # tick 1: two new TCP flows h1 -> h3 at s1; only the first gets a reverse flow (h3 -> h1)
    ok = tcp_rule("h1", "h3", 1, 3, 1, 0.05, sport=40000, n=1)
    syn = tcp_rule("h1", "h3", 1, 3, 1, 0.05, sport=40001, n=2)
    m = fc.update(snap(1, all_switches(1, {"s1": switch("s1", [ok, syn])})))
    assert node(m, "s1", "failed_handshake_share") == 0.0                # nothing resolved yet
    rev = FlowStat(match={"in_port": 3, "eth_type": 2048, "ipv4_src": IP["h3"], "ipv4_dst": IP["h1"],
                          "ip_proto": 6, "tcp_src": 80, "tcp_dst": 40000},
                   priority=10, cookie=reactive_cookie(9, False), packet_count=2, byte_count=200,
                   duration_sec=0, duration_nsec=50_000_000, actions=["output:1"], out_ports=[1])
    seen = []
    for k in range(2, 13):
        dur = 0.05 + 0.1 * (k - 1)
        flows = [tcp_rule("h1", "h3", 1, 3, 5 + k, dur, sport=40000, n=1),
                 tcp_rule("h1", "h3", 1, 3, 1, dur, sport=40001, n=2)]
        if k >= 3:
            flows.append(rev)
        m = fc.update(snap(k, all_switches(k, {"s1": switch("s1", flows)})))
        seen.append(node(m, "s1", "failed_handshake_share"))
    # both flows resolve together after 1 s: one failed of two
    assert max(seen) == approx(0.5)
    assert sum(1 for x in seen if x > 0) == 1
    i = int(np.argmax(seen))
    assert seen[i] == approx(0.5)


def test_failed_handshake_zero_without_tcp():
    fc = FeatureCollector(TOPO)
    fc.update(snap(0, all_switches(0)))
    m = fc.update(snap(1, all_switches(1)))
    for n in ("s1", "s2", "s3", "h1", "h6"):
        assert node(m, n, "failed_handshake_share") == 0.0


# ---------------------------------------------------- ports, edges and rates
def ports_s1(k):
    # cumulative counters growing linearly with k (per 0.1 s: port p sends 10*p packets of 100 B)
    return [PortStat(port_no=p, tx_packets=10 * p * k, rx_packets=7 * p * k, tx_bytes=1000 * p * k,
                     rx_bytes=700 * p * k, tx_dropped=3 * k if p == 3 else 0) for p in (1, 2, 3)]


def test_port_to_edge_mapping_and_rates():
    fc = FeatureCollector(TOPO)
    m0 = fc.update(snap(0, all_switches(0, {"s1": switch("s1", ports=ports_s1(0))})))
    assert np.isnan(edge(m0, "s1", "s2", "packet_rate"))                 # first snapshot: NaN rates
    m = fc.update(snap(1, all_switches(1, {"s1": switch("s1", ports=ports_s1(1))})))
    # s1 port 3 -> s2: tx 30 pkt / 0.1 s
    assert edge(m, "s1", "s2", "packet_rate") == approx(300.0)
    assert edge(m, "s1", "s2", "byte_rate") == approx(30000.0)
    assert edge(m, "s1", "h1", "packet_rate") == approx(100.0)   # port 1 tx
    assert edge(m, "s1", "h2", "packet_rate") == approx(200.0)   # port 2 tx
    # host -> switch edges from rx counters at the attached switch
    assert edge(m, "h1", "s1", "packet_rate") == approx(70.0)
    assert edge(m, "h2", "s1", "byte_rate") == approx(14000.0)
    # s2 -> s1 is observed at s2 (its port statistics are absent here), never from s1 rx
    assert np.isnan(edge(m, "s2", "s1", "packet_rate"))
    # inter-arrival: 1 / rate, Poisson variance
    assert edge(m, "s1", "s2", "iat_mean") == approx(1 / 300.0)
    assert edge(m, "s1", "s2", "iat_var") == approx((1 / 300.0) ** 2)
    # buffer overflows = tx_dropped rate
    assert node(m, "s1", "buffer_overflows") == approx(30.0)
    assert np.isnan(node(m, "s1", "queue_occupancy"))                   # not reported -> NaN


def test_lldp_links_override_port_numbering():
    fc = FeatureCollector(TOPO)
    links = [LinkObs("s1", 7, "s2", 3), LinkObs("s2", 3, "s1", 7)]
    sw = lambda k: switch("s1", ports=[PortStat(port_no=7, tx_packets=50 * k)])
    fc.update(snap(0, all_switches(0, {"s1": sw(0)}), links=links))
    m = fc.update(snap(1, all_switches(1, {"s1": sw(1)}), links=links))
    assert edge(m, "s1", "s2", "packet_rate") == approx(500.0)


def test_rule_contributes_to_in_and_out_edges():
    fc = FeatureCollector(TOPO)
    fc.update(snap(0, all_switches(0, {"s1": switch("s1", [tcp_rule("h1", "h3", 1, 3, 10, 4.0)])})))
    m = fc.update(snap(1, all_switches(1, {"s1": switch("s1", [tcp_rule("h1", "h3", 1, 3, 30, 4.1)])})))
    for u, v in (("h1", "s1"), ("s1", "s2")):
        assert edge(m, u, v, "flow_duration") == approx(4.1)
        assert edge(m, u, v, "packets_per_flow") == approx(30.0)
        assert edge(m, u, v, "bytes_per_flow") == approx(3000.0)
    assert edge(m, "s1", "h2", "flow_duration") == 0.0                    # no active flow -> 0
    assert edge(m, "s1", "s2", "path_stretch") == approx(1.0)


def test_path_stretch_detour():
    # h3 -> h4 (both on s2, shortest path 2 hops) but the rules send it via s1: 3 switches
    fc = FeatureCollector(TOPO)
    def sws(k, p):
        r2a = tcp_rule("h3", "h4", 1, 3, p, 1.0 + k * 0.1, n=1)                 # s2: in h3, out to s1
        r1 = tcp_rule("h3", "h4", 3, 3, p, 1.0 + k * 0.1, n=2, ingress=False)  # s1: back to s2
        return all_switches(k, {"s2": switch("s2", [r2a]), "s1": switch("s1", [r1])})
    fc.update(snap(0, sws(0, 10)))
    m = fc.update(snap(1, sws(1, 20)))
    # used: 2 switches with packets (s1, s2) + 1 = 3 hops vs shortest 2 -> 1.5
    assert edge(m, "s2", "s1", "path_stretch") == approx(1.5)


# -------------------------------------------------------------- control
def test_controller_and_control_edges():
    fc = FeatureCollector(TOPO)
    def sws(k):
        return [switch(s, pin=(i + 1) * 20 * k, fm=(i + 1) * 10 * k, rtt=0.5 + (0.3 if k >= 5 else 0.0))
                for i, s in enumerate(TOPO.switches)]
    m0 = fc.update(snap(0, sws(0)))
    assert np.isnan(node(m0, "c0", "packet_in_rate"))
    assert node(m0, "c0", "cpu_util") == 10.0 and node(m0, "c0", "mem_util") == 5.0
    m = fc.update(snap(1, sws(1)))
    assert node(m, "c0", "packet_in_rate") == approx((20 + 40 + 60) / 0.1)
    assert node(m, "c0", "flow_mod_rate") == approx((10 + 20 + 30) / 0.1)
    # Packet-In on switch -> controller, Flow-Mod on controller -> switch
    assert edge(m, "s2", "c0", "packet_rate") == approx(400.0)
    assert edge(m, "s2", "c0", "byte_rate") == approx(40000.0)
    assert edge(m, "c0", "s2", "packet_rate") == approx(200.0)
    assert edge(m, "c0", "s3", "byte_rate") == approx(30 * 80 / 0.1)
    # flow features do not apply to control edges
    assert np.isnan(edge(m, "s1", "c0", "flow_duration"))
    assert np.isnan(edge(m, "s1", "c0", "iat_mean"))
    # delay residual against the warm-up median
    assert edge(m, "s1", "c0", "delay_residual") == approx(0.0)
    fc.end_warmup()
    for k in range(2, 6):
        m = fc.update(snap(k, sws(k)))
    assert edge(m, "s1", "c0", "delay_residual") == approx(0.3)
    assert edge(m, "c0", "s1", "delay_residual") == approx(0.3)


def test_missing_switch_gives_nan_controller_rates():
    fc = FeatureCollector(TOPO)
    fc.update(snap(0, all_switches(0)))
    m = fc.update(snap(1, [switch("s1"), switch("s2")]))
    assert np.isnan(node(m, "c0", "packet_in_rate"))
    assert np.isnan(node(m, "s3", "tcam_util"))
    assert not np.isnan(node(m, "s1", "tcam_util"))


def test_tcam_util_capacity():
    fc = FeatureCollector(TOPO)
    m = fc.update(snap(0, all_switches(0, {"s1": switch("s1", active=500, max_entries=1000),
                                            "s2": switch("s2", active=2000, max_entries=None)})))
    assert node(m, "s1", "tcam_util") == approx(0.5)
    assert node(m, "s2", "tcam_util") == approx(2000 / GeneratorCfg().tcam_capacity)
    assert GeneratorCfg().tcam_capacity == build_inventory(TOPO)["tcam_capacity"]


# --------------------------------------------------------------- policy
def test_priority_conflicts_and_overlap():
    a = {"eth_type": 2048, "ipv4_dst": "10.0.0.6", "ip_proto": 6, "tcp_dst": 22}
    b = {"eth_type": 2048, "ipv4_src": "10.0.0.1", "ipv4_dst": "10.0.0.6"}
    c = {"eth_type": 2048, "ipv4_dst": "10.0.0.0/24"}
    d = {"eth_type": 2048, "ipv4_dst": "10.0.1.0/24"}
    assert matches_overlap(a, b) and matches_overlap(a, c) and not matches_overlap(c, d)
    rules = [(0, 100, a, "drop"), (0, 100, b, "output:2"), (0, 100, c, "output:3"),
             (0, 100, d, "drop"), (0, 50, b, "drop"), (1, 100, a, "output:1")]
    # same table & priority 100: (a,b) (a,c) (b,c) differ in action and overlap; d overlaps nothing
    assert count_priority_conflicts(rules) == 3
    assert count_priority_conflicts([(0, 1, a, "drop"), (0, 1, b, "drop")]) == 0   # same action


def test_policy_features_conflicts_and_divergence():
    acl = FlowStat(match={"eth_type": 2048, "ipv4_dst": IP["h6"], "ip_proto": 6, "tcp_dst": 22},
                   priority=30000, cookie=make_cookie(KIND_BASELINE, 7), actions=[], duration_sec=100)
    approved = {rule_signature("s3", acl.match, acl.priority, acl.actions),
                rule_signature("s3", {}, 0, ["output:controller"])}
    rogue = FlowStat(match={"eth_type": 2048, "ipv4_src": IP["h1"], "ipv4_dst": IP["h6"]},
                     priority=30000, cookie=0, actions=["output:2"], out_ports=[2], duration_sec=4)
    fwd = tcp_rule("h1", "h5", 3, 1, 10, 2.0, ingress=False)            # reactive: excluded
    pol = PolicyState(version=3, digest="abc", approved=sorted(approved))
    fc = FeatureCollector(TOPO)
    m = fc.update(snap(0, all_switches(0, {"s3": switch("s3", [acl, fwd])}), policy=pol))
    assert node(m, "s3", "version_divergence") == 0.0
    assert node(m, "s3", "priority_conflicts") == 0.0
    # rule age: IPv4 rules except the static baseline ones -> only the reactive rule (2 s)
    assert node(m, "s3", "rule_age") == approx(2.0)
    pol2 = PolicyState(version=3, digest="abc", approved=None)            # unchanged set
    m = fc.update(snap(1, all_switches(1, {"s3": switch("s3", [acl, fwd, rogue])}), policy=pol2))
    # considered: table-miss, acl, rogue -> 1 of 3 not approved
    assert node(m, "s3", "version_divergence") == approx(1 / 3)
    assert node(m, "s3", "priority_conflicts") == 1.0                    # rogue vs acl (overlap, prio, action)
    assert node(m, "s3", "rule_age") == approx((2.0 + 4.0) / 2)
    # s1's table-miss rule is not in this approved set (it lists s3 rules only)
    assert node(m, "s1", "version_divergence") == approx(1.0)


def test_divergence_nan_without_policy():
    fc = FeatureCollector(TOPO)
    m = fc.update(snap(0, all_switches(0)))
    assert np.isnan(node(m, "s1", "version_divergence"))


# ---------------------------------------------------------- first snapshot
def test_first_snapshot_nans_and_shapes():
    fc = FeatureCollector(TOPO)
    m = fc.update(snap(0, all_switches(0, {"s1": switch("s1", [tcp_rule("h1", "h3", 1, 3, 10, 1.0)],
                                                           ports=ports_s1(0))})), received_at=1.0)
    assert m.validate_shape(TOPO.n_nodes, TOPO.n_edges)
    assert m.tick == 0 and m.seq == 0
    for f in ("src_entropy", "dst_entropy", "new_flow_share", "buffer_overflows"):
        assert np.isnan(node(m, "s1", f))
    assert np.isnan(node(m, "c0", "packet_in_rate"))
    assert np.isnan(edge(m, "s1", "s2", "packet_rate"))
    assert np.isnan(edge(m, "s1", "s2", "flow_duration"))
    # not-measured-by-role cells stay NaN; topology features are always present
    assert np.isnan(node(m, "h1", "cpu_util")) and np.isnan(node(m, "c0", "src_entropy"))
    np.testing.assert_allclose(m.node_values[:, NI["degree"]], TOPO.degree())
    np.testing.assert_allclose(m.node_values[:, NI["betweenness"]], TOPO.betweenness())
    assert not np.isinf(m.node_values).any() and not np.isinf(m.edge_values).any()


def test_tick_numbering_from_origin():
    fc = FeatureCollector(TOPO)
    fc.set_origin((GRID0 - 1) * 0.1)          # run start one grid step before the first snapshot
    m0 = fc.update(snap(0, all_switches(0)))
    m5 = fc.update(snap(5, all_switches(5)))
    assert (m0.tick, m5.tick) == (0, 5) and (m0.seq, m5.seq) == (0, 1)


def test_scaled_topology_runs():
    topo = Topology.scaled(10, 50)
    fc = FeatureCollector(topo)
    sws = [SwitchStats(name=s, dpid=int(s[1:]), packet_in=0, flow_mod=0, echo_rtt_ms=0.3,
                       table=TableStat(active_count=1), ports=[], flows=[table_miss()]) for s in topo.switches]
    m = fc.update(Snapshot(seq=0, tick=GRID0, timestamp=GRID0 * 0.1, switches=sws))
    assert m.validate_shape(topo.n_nodes, topo.n_edges)
    inv = build_inventory(topo)
    assert len(inv["hosts"]) == 50 and len({h["ip"] for h in inv["hosts"].values()}) == 50


# ------------------------------------------------------- refinements
def test_rst_reply_counts_as_failed_handshake():
    """A reverse flow of a single packet (RST or bare SYN-ACK) does not answer the handshake."""
    def rev(sport, pkts):
        return FlowStat(match={"in_port": 3, "eth_type": 2048, "ipv4_src": IP["h3"], "ipv4_dst": IP["h1"],
                               "ip_proto": 6, "tcp_src": 80, "tcp_dst": sport},
                        priority=10, cookie=reactive_cookie(50 + sport, False), packet_count=pkts,
                        byte_count=60 * pkts, duration_sec=0, actions=["output:1"], out_ports=[1])
    for rev_pkts, expected in ((1, 1.0), (5, 0.0)):
        fc = FeatureCollector(TOPO)
        fc.update(snap(0, all_switches(0)))
        seen = []
        for k in range(1, 14):
            flows = [tcp_rule("h1", "h3", 1, 3, 0, 0.1 * k, sport=41000, n=1)]   # 1 packet (via controller)
            if k >= 2:
                flows.append(rev(41000, rev_pkts))
            m = fc.update(snap(k, all_switches(k, {"s1": switch("s1", flows)})))
            seen.append(node(m, "s1", "failed_handshake_share"))
        assert max(seen) == approx(expected), (rev_pkts, seen)
        assert node(m, "h1", "failed_handshake_share") in (0.0, approx(expected))


def test_stale_snapshot_rejected():
    from dt_catgard.collector.features import StaleSnapshot
    fc = FeatureCollector(TOPO)
    fc.update(snap(0, all_switches(0)))
    fc.update(snap(2, all_switches(2)))
    with pytest.raises(StaleSnapshot):
        fc.update(snap(1, all_switches(1)))
    m = fc.update(snap(3, all_switches(3)))
    assert m.tick == 3 and m.seq == 2


def test_timestamp_modes_and_twin_acceptance():
    """Messages from snapshots taken with a few ms of scheduling jitter pass the twin's checks."""
    from dt_catgard.config import TwinCfg
    from dt_catgard.twin.twin import run_twin
    origin = (GRID0 - 1) * 0.1
    msgs = {}
    for mode in ("measured", "grid"):
        fc = FeatureCollector(TOPO, timestamp_mode=mode, origin=origin)
        out = []
        for k in range(60):
            s = snap(k, all_switches(k))
            s.timestamp += 0.0004 if mode == "measured" else 0.003     # send jitter of the app
            m = fc.update(s, received_at=s.timestamp + 0.01)
            m.timestamp -= origin
            m.received_at -= origin
            out.append(m)
        msgs[mode] = out
    assert msgs["grid"][5].timestamp == approx(0.6)
    assert msgs["grid"][5].meta["measured_at"] - origin == approx(0.603)
    for mode, ms in msgs.items():
        recs = run_twin(TOPO, TwinCfg(), ms, 60, tick_s=0.1)
        assert sum(r.accepted for r in recs) == 60, mode
        assert not any(r.quarantined for r in recs), mode


def test_policy_violation_attack_rules_as_reported_by_the_switch():
    """The two rules of stand/mininet/attacks.py (bypass above the ACL, shadow at the ACL's
    priority) next to the approved ACL of the Ryu app: one conflict, two unapproved rules."""
    acl_match = {"eth_type": 2048, "ip_proto": 6, "ipv4_dst": IP["h6"], "tcp_dst": 22}
    allow_match = dict(acl_match, ipv4_src=IP["h5"])
    acl = FlowStat(match=acl_match, priority=30000, cookie=make_cookie(KIND_BASELINE, 3), actions=[], duration_sec=50)
    allow = FlowStat(match=allow_match, priority=30001, cookie=make_cookie(KIND_BASELINE, 4), actions=["goto:1"],
                     duration_sec=50)
    goto = FlowStat(match={}, priority=0, cookie=make_cookie(KIND_BASELINE, 0), actions=["goto:1"], duration_sec=50)
    miss = FlowStat(match={}, priority=0, cookie=make_cookie(KIND_BASELINE, 1), table_id=1,
                    actions=["output:controller"], duration_sec=50)
    base = [goto, acl, allow, miss]
    approved = sorted(rule_signature("s3", r.match, r.priority, r.actions) for r in base)
    bypass = FlowStat(match={"eth_type": 2048, "ip_proto": 6, "ipv4_src": IP["h1"], "ipv4_dst": IP["h6"], "tcp_dst": 22},
                      priority=30010, cookie=0, actions=["output:2"], out_ports=[2], duration_sec=3)
    shadow = FlowStat(match={"eth_type": 2048, "ipv4_src": IP["h1"], "ipv4_dst": IP["h6"]},
                      priority=30000, cookie=0, actions=["output:2"], out_ports=[2], duration_sec=3)
    pol = PolicyState(version=0, digest="d0", approved=approved)

    def sw(flows):
        return SwitchStats(name="s3", dpid=3, packet_in=0, flow_mod=0, echo_rtt_ms=0.5,
                           table=TableStat(active_count=len(flows)), ports=None, flows=flows)
    fc = FeatureCollector(TOPO)
    m = fc.update(snap(0, all_switches(0, {"s3": sw(base)}), policy=pol))
    assert node(m, "s3", "priority_conflicts") == 0.0
    assert node(m, "s3", "version_divergence") == 0.0
    m = fc.update(snap(1, all_switches(1, {"s3": sw(base + [bypass, shadow])}), policy=pol))
    assert node(m, "s3", "priority_conflicts") == 1.0          # shadow vs ACL drop
    assert node(m, "s3", "version_divergence") == approx(2 / 6)


def test_version_divergence_counts_missing_required_rules():
    """A deleted or changed approved ACL (attack set v2, acl_tamper) is divergence from the policy once the
    snapshot lists the rules that must be installed; without that list (recordings before 15.10.2026) the
    feature is what it was."""
    acl_match = {"eth_type": 2048, "ip_proto": 6, "ipv4_dst": IP["h6"], "tcp_dst": 22}
    acl = FlowStat(match=acl_match, priority=30000, cookie=make_cookie(KIND_BASELINE, 3), actions=[], duration_sec=50)
    changed = FlowStat(match=acl_match, priority=30000, cookie=make_cookie(KIND_BASELINE, 3), actions=["goto:1"],
                       duration_sec=50)
    goto = FlowStat(match={}, priority=0, cookie=make_cookie(KIND_BASELINE, 0), actions=["goto:1"], duration_sec=50)
    miss = FlowStat(match={}, priority=0, cookie=make_cookie(KIND_BASELINE, 1), table_id=1,
                    actions=["output:controller"], duration_sec=50)
    base = [goto, acl, miss]
    approved = sorted(rule_signature("s3", r.match, r.priority, r.actions) for r in base)
    other = rule_signature("s1", {}, 0, ["goto:1"])           # required at another switch: not counted at s3

    def sw(flows):
        return SwitchStats(name="s3", dpid=3, packet_in=0, flow_mod=0, echo_rtt_ms=0.5,
                           table=TableStat(active_count=len(flows)), ports=None, flows=flows)
    for required, deleted, modified in ((approved + [other], 1 / 3, 2 / 4), (None, 0.0, 1 / 3)):
        pol = PolicyState(version=0, digest="d%s" % (required is None), approved=approved + [other], required=required)
        fc = FeatureCollector(TOPO)
        m = fc.update(snap(0, all_switches(0, {"s3": sw(base)}), policy=pol))
        assert node(m, "s3", "version_divergence") == 0.0
        m = fc.update(snap(1, all_switches(1, {"s3": sw([goto, miss])}), policy=pol))
        assert node(m, "s3", "version_divergence") == approx(deleted)        # 1 missing of 2 + 1
        m = fc.update(snap(2, all_switches(2, {"s3": sw([goto, changed, miss])}), policy=pol))
        assert node(m, "s3", "version_divergence") == approx(modified)       # changed: not approved, and missing
        m = fc.update(snap(3, all_switches(3, {"s3": sw(base)}), policy=pol))
        assert node(m, "s3", "version_divergence") == 0.0                    # restored


# ------------------------------------------------------- deferred flow tables
FLOW_NODE = ["src_entropy", "dst_entropy", "new_flow_share", "failed_handshake_share", "rule_age",
             "priority_conflicts", "version_divergence"]
FLOW_EDGE = ["flow_duration", "packets_per_flow", "bytes_per_flow", "path_stretch"]


def _sequence(n=7):
    """Snapshots with growing flows (h1 -> h6 across s1-s2-s3, a new flow h2 -> h3 from k = 2),
    port counters at s1 and a policy; enough to exercise every flow feature."""
    out = []
    for k in range(n):
        f16 = lambda i_n, o, ing, nn: tcp_rule("h1", "h6", i_n, o, 5 + 10 * k, 1.0 + 0.1 * k, ingress=ing, n=nn)
        s1 = [f16(1, 3, True, 1)]
        s2 = [f16(3, 4, False, 1)]
        s3 = [f16(3, 2, False, 1)]
        if k >= 2:
            s1.append(tcp_rule("h2", "h3", 2, 3, 2 + 3 * (k - 2), 0.1 * (k - 1), sport=41000, n=2))
            s2.append(tcp_rule("h2", "h3", 3, 1, 2 + 3 * (k - 2), 0.1 * (k - 1), sport=41000, ingress=False, n=2))
        sws = {"s1": switch("s1", s1, ports=ports_s1(k), pin=4 * k, fm=2 * k),
               "s2": switch("s2", s2, pin=3 * k, fm=k), "s3": switch("s3", s3, pin=k, fm=k)}
        out.append(snap(k, all_switches(k, sws), policy=PolicyState(version=1, digest="d", approved=[])))
    return out


def _cols(m):
    nv = m.node_values[:, [NI[f] for f in FLOW_NODE]]
    ev = m.edge_values[:, [EI[f] for f in FLOW_EDGE]]
    return nv, ev


def _other(m):
    keep_n = [j for f, j in NI.items() if f not in FLOW_NODE]
    keep_e = [j for f, j in EI.items() if f not in FLOW_EDGE]
    return m.node_values[:, keep_n], m.edge_values[:, keep_e]


def test_deferred_flow_tables_arrive_with_the_next_message():
    direct = FeatureCollector(TOPO)
    deferred = FeatureCollector(TOPO, defer_flows=True)
    a, b = [], []
    for s in _sequence():
        a.append(direct.update(s))
        b.append(deferred.update(s))
        assert deferred.finish() is True                 # tables queued by update are processed now
    for k in range(len(a)):
        for x, y in zip(_other(a[k]), _other(b[k])):     # per-tick features: same message, same values
            np.testing.assert_array_equal(x, y)
    assert all(np.isnan(c).all() for c in _cols(b[0]))  # nothing processed before the first message
    for k in range(len(a) - 1):                          # flow features: one message later, same values
        for x, y in zip(_cols(a[k]), _cols(b[k + 1])):
            np.testing.assert_array_equal(x, y)
    assert not np.isnan(_cols(b[3])[1]).all()            # and they are really there
    assert deferred.finish() is False                    # nothing queued twice
