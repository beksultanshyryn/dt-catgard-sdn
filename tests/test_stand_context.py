"""response/stand_context.py: the response module's twin state from raw Ryu snapshots -- aggregates from
reactive ingress rules (spoofed sources by input port), table-miss traffic from port counters, unapproved
and missing policy rules and the traffic linked to them, ground-truth labels of an episode."""
import copy
import json
import os
import sys

import numpy as np

import pytest

from dt_catgard.collector.inventory import build_inventory
from dt_catgard.collector.snapshot import KIND_BASELINE, make_cookie, reactive_cookie, rule_signature
from dt_catgard.response import PolicyEvaluator, evaluate_ground_truth, generate_candidates, run_nsga2
from dt_catgard.response.stand_context import NEW_FLOW_RATE_MIN, OTHER_RELEVANCE, StandTwinState, label_aggregates
from dt_catgard.topology import Topology

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from of_encode import flows_of  # noqa: E402

TOPO = Topology.fig3_1()
INV = json.loads(json.dumps(build_inventory(TOPO, tcam_capacity=20000)))
IP = {h: d["ip"] for h, d in INV["hosts"].items()}
PORT = {h: d["port"] for h, d in INV["hosts"].items()}
SW = {h: d["switch"] for h, d in INV["hosts"].items()}


def _row(match, prio, cookie, pk, by, dur, table, actions, out_ports=()):
    return [match, prio, cookie, pk, by, int(dur), int((dur % 1) * 1e9), 10 if table == 1 else 0, 0, table,
            list(actions), list(out_ports)]


def _acl(server="h6", port=22, allow="h5"):
    base = {"eth_type": 2048, "ip_proto": 6, "ipv4_dst": IP[server], "tcp_dst": port}
    allow_m = dict(base, ipv4_src=IP[allow])
    return [(base, 30000, []), (allow_m, 30001, ["goto:1"])]


def _snapshots(acl_present=True, bypass=False, t1=0.0, t2=1.6, miss_rate=None, extra=None, h1_pps=100.0,
               ipv6_drop=False):
    """Two snapshots: every switch reports its flow table and ports at t1 and t2. ``extra``: packets/s on a
    host's port that no rule explains (default 500 at h2); ``miss_rate``: the table-miss entry of table 1 of
    every switch with its counter growing at this rate; ``ipv6_drop``: the IPv6 drop of table 0."""
    snaps = []
    acl = _acl()
    approved = [rule_signature(SW["h6"], m, p, a) for m, p, a in acl]
    extra = {"h2": 500.0} if extra is None else extra
    span = t2 - t1

    def n(x):                      # counters are integers
        return int(round(x))
    for k, t in enumerate((t1, t2)):
        f = k  # counters grow from the first to the second snapshot
        sw_rows = {s: [] for s in TOPO.switches}
        # h1 -> h3 tcp 5001, reactive ingress at s1: 100 pkt/s, 1000 B
        sw_rows["s1"].append(_row({"eth_type": 2048, "in_port": PORT["h1"], "ipv4_src": IP["h1"], "ipv4_dst": IP["h3"],
                                   "ip_proto": 6, "tcp_src": 40000, "tcp_dst": 5001},
                                  10, reactive_cookie(1, True), n(h1_pps * span * f), n(h1_pps * span * 1000 * f), 5 + t, 1,
                                  ["output:3"]))
        for s in TOPO.switches:
            if miss_rate is not None:
                sw_rows[s].append(_row({}, 0, make_cookie(KIND_BASELINE, 2), n(miss_rate * span * f),
                                       n(64 * miss_rate * span * f), 100 + t, 1, ["output:controller"]))
            if ipv6_drop:
                sw_rows[s].append(_row({"eth_type": 0x86DD}, 2, make_cookie(KIND_BASELINE, 3), 0, 0, 100 + t, 0, []))
        # spoofed source from h2's port to h3 (address not in the inventory): 50 pkt/s
        sw_rows["s1"].append(_row({"eth_type": 2048, "in_port": PORT["h2"], "ipv4_src": "10.9.9.9", "ipv4_dst": IP["h3"],
                                   "ip_proto": 6, "tcp_src": 1234, "tcp_dst": 443},
                                  10, reactive_cookie(2, True), 80 * f, 8000 * f, 5 + t, 1, ["output:3"]))
        # exfiltration h4 -> h6:22, reactive ingress at s2: 50 pkt/s
        sw_rows[SW["h4"]].append(_row({"eth_type": 2048, "in_port": PORT["h4"], "ipv4_src": IP["h4"],
                                       "ipv4_dst": IP["h6"], "ip_proto": 6, "tcp_src": 50000, "tcp_dst": 22},
                                      10, reactive_cookie(3, True), 80 * f, 6400 * f, 5 + t, 1, ["output:4"]))
        if acl_present:
            for m, p, a in acl:
                sw_rows[SW["h6"]].append(_row(m, p, 0, 0, 0, 100 + t, 0, a))
        if bypass:
            sw_rows[SW["h6"]].append(_row({"eth_type": 2048, "ipv4_src": IP["h4"], "ipv4_dst": IP["h6"], "ip_proto": 6,
                                           "tcp_dst": 22}, 30010, 0, 80 * f, 6400 * f, 5 + t, 0,
                                          ["output:%d" % PORT["h6"]], [PORT["h6"]]))
        switches = []
        for s in TOPO.switches:
            ports = []
            for p, node in INV["switches"][s]["ports"].items():
                rx = 0.0
                if node == "h1":
                    rx = h1_pps * span * f
                elif node == "h2":
                    rx = 80 * f                  # the spoofed rule ...
                elif node == "h4":
                    rx = 80 * f
                rx = n(rx + extra.get(node, 0.0) * span * f)   # ... plus packets no rule explains: table-miss traffic
                ports.append(dict(port_no=int(p), rx_packets=rx, rx_bytes=100 * rx, tx_packets=rx, tx_bytes=100 * rx))
            switches.append(dict(name=s, dpid=int(s[1:]), table={"active_count": 40 + len(sw_rows[s]),
                                                                  "max_entries": 20000},
                                 ports=ports, flows=sw_rows[s], flows_t=t, ports_t=t))
        snaps.append(dict(format="dtcg-snapshot-1", seq=k, tick=k, timestamp=t, switches=switches,
                          links=[dict(src="s1", src_port=3, dst="s2", dst_port=3, delay_ms=1.0)],
                          policy=dict(version=0, digest="x", approved=approved, required=approved)))
    return snaps


def _state(**kw):
    st = StandTwinState(INV, TOPO)
    for s in _snapshots(**kw):
        st.feed(s)
    return st


def test_aggregates_rates_spoofing_and_table_miss():
    st = _state()
    assert st.ready()
    aggs, rules = st.snapshot_aggregates()
    by = {a["key"]: a for a in aggs}
    a = by[("h1", "h1", "h3", "tcp", 5001)]
    assert abs(a["pkt_rate"] - 100.0) < 1e-6 and abs(a["byte_rate"] - 100000.0) < 1e-6 and a["flows"] == 1
    sp = by[("spoofed", "h2", "h3", "tcp", 443)]
    assert sp["spoofed"] and abs(sp["pkt_rate"] - 50.0) < 1e-6
    res = [x for x in aggs if x["residual"]]
    assert len(res) == 1 and res[0]["phys"] == "h2" and res[0]["dst"] is None
    assert abs(res[0]["pkt_rate"] - 500.0) < 1e-6            # 550 pkt/s on the port, 50 explained
    assert all(r["authorised"] for r in rules)                # only the approved ACL
    assert by[("h4", "h4", "h6", "tcp", 22)]["via"] is None   # nothing unapproved
    links = st.link_loads()
    assert abs(links[("h1", "s1")] - 8 * 100 * 100) < 1e-6    # rx of h1's port, bit/s


def test_bypass_rule_is_unapproved_and_its_traffic_linked():
    st = _state(bypass=True)
    aggs, rules = st.snapshot_aggregates()
    unauth = [r for r in rules if not r["authorised"]]
    assert len(unauth) == 1 and unauth[0]["priority"] == 30010 and unauth[0]["switch"] == SW["h6"]
    exfil = next(a for a in aggs if a["key"] == ("h4", "h4", "h6", "tcp", 22))
    assert exfil["via"] == unauth[0]["ctx_cookie"]            # the approved ACL would drop it
    ep = dict(event="attack_start", id=1, attacker=["h4"], victim="h6", **{"class": "PolicyViolation"},
              params=dict(kind="acl_bypass", subtype="acl_bypass", server="h6", port=22, switch=SW["h6"]))
    ctx, aggs = st.context({"PolicyViolation": 0.55, "DDoS": 0.02, "FlowTableSaturation": 0.02,
                            "ControlPlaneFlood": 0.02}, "PolicyViolation", "h6", episode=ep)
    lab = {a["key"]: a["is_attack"] for a in aggs}
    assert lab[("h4", "h4", "h6", "tcp", 22)] and not lab[("h1", "h1", "h3", "tcp", 5001)]
    assert any(not r.authorised for r in ctx.installed_rules)
    # restore_policy is a candidate and the synthesised policy removes the exfiltration (ground truth)
    cands = generate_candidates(ctx)
    assert any(c.action == "restore_policy" and c.switch == SW["h6"] for c in cands)
    from dt_catgard.config import ResponseCfg
    cfg = ResponseCfg(population=20, generations=5)
    ev = PolicyEvaluator(ctx, cands, cfg, seed=0)
    res = run_nsga2(ev, cfg, seed=0)
    assert res.knee is not None
    rules = [c for c, b in zip(cands, ev.active_mask(res.X[res.knee])) if b]
    gt = evaluate_ground_truth(rules, ctx, cfg)
    assert gt["residual_risk_pct"] < 50.0


def test_missing_acl_is_reported_and_links_the_exfiltration():
    st = _state(acl_present=False)
    aggs, rules = st.snapshot_aggregates()
    missing = [r for r in rules if r["missing"]]
    assert {r["priority"] for r in missing} == {30000, 30001}
    exfil = next(a for a in aggs if a["key"] == ("h4", "h4", "h6", "tcp", 22))
    drop = next(r for r in missing if r["priority"] == 30000)
    assert exfil["via"] == drop["ctx_cookie"]


def test_ddos_labels_and_class_relevance():
    st = _state()
    st.update_baseline()          # everything seen now is "normal" ...
    ep = dict(event="attack_start", id=2, attacker=["h2"], victim="h3", **{"class": "DDoS"},
              params=dict(kind="syn_spoof", dport=443))
    ctx, aggs = st.context({"DDoS": 0.55}, "DDoS", "h3", episode=ep)
    lab = {a["key"]: a["is_attack"] for a in aggs}
    assert lab[("spoofed", "h2", "h3", "tcp", 443)] and lab[("h2", "h2", None, "udp", None)]
    assert not lab[("h1", "h1", "h3", "tcp", 5001)]
    # ... so nothing is suspicious yet (novelty 0); a doubled rate is
    assert max(a["suspicion"] for a in aggs if not a["pseudo"]) < 1e-9
    a = next(x for x in aggs if x["key"] == ("h1", "h1", "h3", "tcp", 5001))
    b = dict(a, pkt_rate=2 * a["pkt_rate"])
    assert abs(st.suspicion(b, "DDoS", "h3") - 0.5) < 1e-6
    assert abs(st.suspicion(b, "DDoS", "h5") - 0.5 * 0.2) < 1e-6   # not towards the victim
    assert np.isclose(st.suspicion(b, "DDoS", "h5", model="novelty"), 0.5)


def test_response_rules_explain_the_traffic_they_drop():
    """A response rule (policy cookie) that drops the table-miss traffic of h2's port: its counters explain
    the port's packets, so no table-miss aggregate is left (the flood is handled, not unexplained)."""
    from dt_catgard.collector.snapshot import policy_cookie
    snaps = _snapshots()
    for k, s in enumerate(snaps):
        sw = next(x for x in s["switches"] if x["name"] == "s1")
        sw["flows"].append(_row({"in_port": PORT["h2"]}, 5, policy_cookie(1, 0), 800 * k, 80000 * k, 3 + s["timestamp"],
                                1, []))
    st = StandTwinState(INV, TOPO)
    for s in snaps:
        st.feed(s)
    assert abs(st.handled()["h2"][0] - 500.0) < 1e-6
    aggs, _ = st.snapshot_aggregates()
    assert not [a for a in aggs if a["residual"]]


def test_flow_tables_as_openflow_entries_give_the_same_state():
    """Snapshots of format dtcg-snapshot-2 (flow tables as OpenFlow entries, "flows_of"; what the Ryu app
    sends and records since 16.10.2026, also to the responder) give the state of the same tables as rows."""
    def consistent(snaps):            # out_ports as the Ryu app gives them with the actions
        snaps = copy.deepcopy(snaps)
        for sn in snaps:
            for sw in sn["switches"]:
                for r in sw["flows"]:
                    r[11] = [int(a[7:]) for a in r[10] if a.startswith("output:") and a[7:].isdigit()]
        return snaps

    for kw in ({}, {"bypass": True}, {"acl_present": False}):
        rows = consistent(_snapshots(**kw))
        binary = copy.deepcopy(rows)
        for sn in binary:
            sn["format"] = "dtcg-snapshot-2"
            for sw in sn["switches"]:
                sw["flows_of"] = flows_of(sw.pop("flows"))
        a, b = StandTwinState(INV, TOPO), StandTwinState(INV, TOPO)
        for x, y in zip(rows, binary):
            a.feed(x)
            b.feed(y)
        assert a.ready() and b.ready()
        assert a.snapshot_aggregates() == b.snapshot_aggregates()
        assert a.link_loads() == b.link_loads()


def test_residuals_are_held_to_the_table_miss_counter():
    """h2's port shows 500 pkt/s that no rule explains (fixture). With the table-miss entry of table 1 in the
    switch's table, the residual is held to the switch's count of table misses: kept when the counter agrees
    (within MIN_RESIDUAL_PPS), scaled to the counter when it is lower, dropped when the scaled value is under
    the floor. Without the entry (fallback) a residual also has to exceed RESIDUAL_SHARE of the port's rate."""
    def residual(**kw):
        aggs, _ = _state(**kw).snapshot_aggregates()
        return {a["phys"]: a["pkt_rate"] for a in aggs if a["residual"]}
    assert residual(miss_rate=520) == pytest.approx({"h2": 500.0})
    assert residual(miss_rate=200) == pytest.approx({"h2": 200.0})
    assert residual(miss_rate=30) == {}
    # a flood of 150 pkt/s on h1's port under 1000 pkt/s of legitimate traffic (13 %): hidden by the share of the
    # fallback, seen with the counter; two floods on one switch share the counter in proportion
    two = dict(extra={"h1": 150.0, "h2": 500.0}, h1_pps=1000.0)
    assert residual(**two) == pytest.approx({"h2": 500.0})
    assert residual(miss_rate=650, **two) == pytest.approx({"h1": 150.0, "h2": 500.0})
    assert residual(miss_rate=325, **two) == pytest.approx({"h1": 75.0, "h2": 250.0})
    assert _state(miss_rate=650).table_miss_rate("s1") == pytest.approx(650.0)
    assert _state().table_miss_rate("s1") is None


def test_rules_of_other_ethertypes_are_not_policy_rules():
    """The IPv6 drop of table 0 (priority 2, eth_type only) is neither an unapproved rule nor a wildcard rule
    of the twin's IPv4 header space (it would shadow every table-1 rule below priority 2)."""
    st = _state(ipv6_drop=True)
    rules = st.policy_rules()
    assert all(r["of_match"].get("eth_type", 2048) == 2048 for r in rules) and all(r["authorised"] for r in rules)
    ctx, _ = st.context({"DDoS": 0.55}, "DDoS", "h3")
    assert len(ctx.installed_rules) == 2 and all(r.match for r in ctx.installed_rules)   # the ACL at h6's switch
    assert st.snapshot_aggregates() == _state().snapshot_aggregates()


def _fts_snapshots(new_rules, n=40, t2=1.6):
    """h1 opens n micro-flows to each of h3, h4, h5 (pooled ports), which answer with n flows each. With
    ``new_rules`` the rules are installed within the window (absent from the first snapshot, one packet
    each); otherwise they are older and count one packet per window step -- the same packet rates."""
    pairs = [("h1", "h3"), ("h1", "h4"), ("h1", "h5"), ("h3", "h1"), ("h4", "h1"), ("h5", "h1")]
    snaps = []
    for k, t in enumerate((0.0, t2)):
        f = k
        sw_rows = {s: [] for s in TOPO.switches}
        counter = 0
        for src, dst in pairs:
            for i in range(n):
                counter += 1
                m = {"eth_type": 2048, "in_port": PORT[src], "ipv4_src": IP[src], "ipv4_dst": IP[dst], "ip_proto": 6,
                     "tcp_src": 40000 + i, "tcp_dst": 2000 + i}
                if new_rules:
                    if k == 1:
                        sw_rows[SW[src]].append(_row(m, 10, reactive_cookie(counter, True), 1, 60, 0.5, 1, ["output:3"]))
                else:
                    sw_rows[SW[src]].append(_row(m, 10, reactive_cookie(counter, True), 2 * f, 120 * f, 5 + t, 1,
                                                 ["output:3"]))
        switches = []
        for s in TOPO.switches:
            ports = []
            for p, node in INV["switches"][s]["ports"].items():
                rx = 2 * n * sum(1 for src, _ in pairs if src == node) * f
                ports.append(dict(port_no=int(p), rx_packets=rx, rx_bytes=60 * rx, tx_packets=rx, tx_bytes=60 * rx))
            switches.append(dict(name=s, dpid=int(s[1:]), table={"active_count": len(sw_rows[s]), "max_entries": 20000},
                                 ports=ports, flows=sw_rows[s], flows_t=t, ports_t=t))
        snaps.append(dict(format="dtcg-snapshot-1", seq=k, tick=k, timestamp=t, switches=switches, links=[],
                          policy=dict(version=0, digest="x", approved=[], required=[])))
    return snaps


def _fts_state(new_rules):
    st = StandTwinState(INV, TOPO)
    for s in _fts_snapshots(new_rules):
        st.feed(s)
    return st


def test_flow_table_saturation_new_entries_fan_out_and_suspicion():
    """The attacker h1 fans out new entries to three hosts; each of them only answers h1 with as many entries.
    The new-entry rate and the fan-out name h1 and not its victims; the suspicion comes from the novelty of
    the new-entry rate (the packet rate is at its normal level)."""
    base = _fts_state(new_rules=False)
    base.update_baseline()
    st = _fts_state(new_rules=True)
    st.baseline, st.baseline_new = dict(base.baseline), dict(base.baseline_new)
    aggs, _ = st.snapshot_aggregates()
    by = {a["key"]: a for a in aggs}
    a13, r31 = by[("h1", "h1", "h3", "tcp", None)], by[("h3", "h3", "h1", "tcp", None)]
    assert a13["flows"] == 40 and a13["new_flows"] == 40 and a13["new_rate"] == pytest.approx(25.0)
    assert a13["pkt_rate"] == pytest.approx(50.0) == by[("h1", "h1", "h3", "tcp", None)]["pkt_rate"]
    assert a13["fan_out"] == 3 and a13["dst_fan_out"] == 1
    assert r31["fan_out"] == 1 and r31["dst_fan_out"] == 3 and r31["new_rate"] == pytest.approx(25.0)
    assert st.relevance(a13, "FlowTableSaturation", "h3") == 1.0
    assert st.relevance(r31, "FlowTableSaturation", "h3") == OTHER_RELEVANCE["FlowTableSaturation"]
    assert st.novelty(a13) == pytest.approx(0.0, abs=1e-6)        # the same packet rate as before
    assert st.novelty_entries(a13) == pytest.approx(1.0)           # ... but entries where there were none
    ctx, aggs = st.context({"FlowTableSaturation": 0.55}, "FlowTableSaturation", "h3")
    assert ctx.suspects == ["h1"]
    sus = {a["key"]: a["suspicion"] for a in aggs}
    assert sus[a13["key"]] == pytest.approx(1.0) and sus[r31["key"]] <= OTHER_RELEVANCE["FlowTableSaturation"]
    # the novelty of the new-entry rate against its baseline, and the share of entries installed in the window
    st.baseline_new[a13["key"]] = 5.0
    assert st.novelty_entries(a13) == pytest.approx(0.8)
    assert st.novelty_entries(dict(a13, new_rate=0.0)) == 0.0
    assert st.suspicion(dict(a13, new_flows=10), "FlowTableSaturation", "h3") == pytest.approx(0.8)
    st.baseline_new[a13["key"]] = 25.0
    assert st.suspicion(dict(a13, new_flows=10), "FlowTableSaturation", "h3") == pytest.approx(0.25)
    # long-lived entries, however many, are not the signature of the class
    old = {a["key"]: a for a in base.snapshot_aggregates()[0]}
    assert old[a13["key"]]["new_flows"] == 0 and old[a13["key"]]["fan_out"] == 0
    assert base.relevance(old[a13["key"]], "FlowTableSaturation", "h3") == OTHER_RELEVANCE["FlowTableSaturation"]
    assert base.context({"FlowTableSaturation": 0.55}, "FlowTableSaturation", "h3")[0].suspects == []
    assert NEW_FLOW_RATE_MIN <= 25.0


def test_policy_violation_labels_only_the_linked_reverse_direction():
    """acl_bypass / acl_tamper / rewrite_tunnel: the attacker's connection to the service port is the attack;
    the server's traffic back to the attacker only when it flows through the unapproved rule (linked)."""
    ep = dict(event="attack_start", id=1, attacker=["h4"], victim="h6", **{"class": "PolicyViolation"},
              params=dict(kind="acl_bypass", subtype="acl_bypass", server="h6", port=22, switch=SW["h6"]))

    def agg(phys, dst, dport, via=None, pseudo=False):
        return dict(key=(phys, phys, dst, "tcp", dport), src=phys, phys=phys, dst=dst, proto="tcp", dport=dport,
                    pkt_rate=1.0, byte_rate=1.0, flows=1, residual=False, via=via, pseudo=pseudo, spoofed=False)
    aggs = [agg("h4", "h6", 22), agg("h6", "h4", None), agg("h6", "h4", None, via=7), agg("h4", "h6", 80),
            agg("h4", "h6", 22, via=7)]
    label_aggregates(aggs, ep)
    assert [a["is_attack"] for a in aggs] == [True, False, True, False, True]
    ep["params"]["kind"] = "rewrite_tunnel"
    ep["params"]["via_port"] = 8022
    label_aggregates(aggs + [agg("h4", "h6", 8022)], ep)
    assert [a["is_attack"] for a in aggs] == [False, False, True, False, True]


def test_response_eval_collateral_is_the_pre_existing_attack_labelled_traffic():
    """stand/scripts/response_eval.py: the attack-labelled aggregates' rates before the episode."""
    import importlib.util
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "stand", "scripts", "response_eval.py")
    spec = importlib.util.spec_from_file_location("response_eval_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    fwd, back, other = ("h4", "h4", "h6", "tcp", 22), ("h6", "h6", "h4", "tcp", None), ("h1", "h1", "h3", "tcp", 5001)
    before = dict(attack_keys=[fwd, back])
    assert mod.collateral(before, [{back: 100.0, other: 5.0}, {back: 120.0}]) == pytest.approx(110.0)
    assert mod.collateral(before, [{other: 5.0}]) == 0.0
    assert mod.collateral(before, []) is None
