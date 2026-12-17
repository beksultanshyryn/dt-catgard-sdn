"""Parsing of ovs-ofctl output (Open vSwitch 3.3.9, OpenFlow 1.3) for the comparison of the twin with
the switches (stand/scripts/twin_vs_ovs.py): the rows must be what the Ryu app reports for the same rules."""
import importlib.util
import os

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("twin_vs_ovs", os.path.join(HERE, "..", "stand", "scripts", "twin_vs_ovs.py"))
T = importlib.util.module_from_spec(spec)
spec.loader.exec_module(T)

FLOWS = """OFPST_FLOW reply (OF1.3) (xid=0x2):
 cookie=0x0, duration=122.556s, table=0, n_packets=129, n_bytes=7740, priority=65535,dl_dst=01:80:c2:00:00:0e,dl_type=0x88cc actions=CONTROLLER:65535
 cookie=0xd7c6010000010001, duration=122.559s, table=0, n_packets=0, n_bytes=0, priority=2,ipv6 actions=drop
 cookie=0xd7c6010000010000, duration=122.560s, table=0, n_packets=595830, n_bytes=463816520, priority=0 actions=goto_table:1
 cookie=0x3000001000001, duration=0.084s, table=0, n_packets=0, n_bytes=0, priority=30000,tcp,nw_dst=10.0.0.6,tp_dst=22 actions=drop
 cookie=0xd7c60200001e1a26, duration=69.488s, table=1, n_packets=988, n_bytes=817092, idle_timeout=10, priority=10,tcp,in_port=3,nw_src=10.0.0.5,nw_dst=10.0.0.1,tp_src=54808,tp_dst=5001 actions=output:1
 cookie=0x2000000000009, duration=0.040s, table=1, n_packets=3, n_bytes=180, idle_timeout=10, priority=10,udp,in_port=2,nw_src=10.0.0.2,nw_dst=10.0.0.3,tp_src=5353,tp_dst=53 actions=output:3
 cookie=0x200000000000b, duration=0.029s, table=1, n_packets=0, n_bytes=0, idle_timeout=10, priority=10,icmp,in_port=3,nw_src=10.0.0.3,nw_dst=10.0.0.1 actions=output:1
 cookie=0x3000002000001, duration=1.003s, table=1, n_packets=0, n_bytes=0, priority=5,ip,nw_src=10.0.0.0/24 actions=meter:5,output:2
"""

PORTS = """OFPST_PORT reply (OF1.3) (xid=0x2): 3 ports
  port LOCAL: rx pkts=0, bytes=0, drop=0, errs=0, frame=0, over=0, crc=0
           tx pkts=0, bytes=0, drop=0, errs=0, coll=0
           duration=3.289s
  port  1: rx pkts=745, bytes=449428, drop=0, errs=0, frame=0, over=0, crc=0
           tx pkts=1317, bytes=1231310, drop=2, errs=?, coll=0
           duration=3.291s
  port  3: rx pkts=1424, bytes=1297472, drop=1, errs=0, frame=0, over=0, crc=0
           tx pkts=854, bytes=517446, drop=0, errs=0, coll=0
           duration=3.292s
"""


def test_parse_ports():
    p = T.parse_ports(PORTS)
    assert sorted(p) == [1, 3]                                   # LOCAL left out
    assert p[1]["rx_packets"] == 745 and p[1]["tx_bytes"] == 1231310 and p[1]["tx_dropped"] == 2
    assert p[1]["tx_errors"] is None and p[3]["rx_dropped"] == 1 and p[3]["tx_packets"] == 854


def test_parse_flows_as_the_ryu_app_reports_them():
    rows = T.parse_flows(FLOWS)
    assert len(rows) == 8
    lldp, v6, goto, acl, tcp, udp, icmp, meter = rows
    assert lldp == [{"eth_dst": "01:80:c2:00:00:0e", "eth_type": 0x88CC}, 65535, 0, 129, 7740, 122, 556000000,
                    0, 0, 0, ["output:controller"], []]
    assert v6[0] == {"eth_type": 0x86DD} and v6[10] == [] and v6[2] == 0xD7C6010000010001
    assert goto[0] == {} and goto[1] == 0 and goto[10] == ["goto:1"] and goto[3] == 595830
    assert acl[0] == {"eth_type": 0x0800, "ip_proto": 6, "ipv4_dst": "10.0.0.6", "tcp_dst": 22} and acl[10] == []
    assert tcp == [{"eth_type": 0x0800, "ip_proto": 6, "in_port": 3, "ipv4_src": "10.0.0.5", "ipv4_dst": "10.0.0.1",
                    "tcp_src": 54808, "tcp_dst": 5001}, 10, 0xD7C60200001E1A26, 988, 817092, 69, 488000000, 10, 0, 1,
                   ["output:1"], [1]]
    assert udp[0]["udp_src"] == 5353 and udp[0]["udp_dst"] == 53 and udp[0]["ip_proto"] == 17
    assert icmp[0] == {"eth_type": 0x0800, "ip_proto": 1, "in_port": 3, "ipv4_src": "10.0.0.3", "ipv4_dst": "10.0.0.1"}
    assert meter[0] == {"eth_type": 0x0800, "ipv4_src": ["10.0.0.0", "255.255.255.0"]}
    assert meter[10] == ["meter:5", "output:2"] and meter[11] == [2]


def test_rows_feed_the_collector():
    """The parsed rows are valid FlowStat rows for the collector's feature code."""
    from dt_catgard.collector.features import parse_rule
    from dt_catgard.collector.snapshot import FlowStat
    rules = [parse_rule(FlowStat(*r)) for r in T.parse_flows(FLOWS)]
    tcp = rules[4]
    assert tcp.is_ip and tcp.src_ip == "10.0.0.5" and tcp.dst_ip == "10.0.0.1" and tcp.out_ports == (1,)
    assert tcp.proto == 6 and tcp.sport == 54808 and tcp.dport == 5001 and tcp.in_port == 3
    assert rules[7].masked and not rules[2].terminal
