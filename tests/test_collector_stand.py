"""Stand scripts: compile check and the pure-Python parts (no ryu / mininet imports)."""
import importlib.util
import json
import os
import py_compile
import random
import sys

import pytest

from dt_catgard.collector import snapshot as S
from dt_catgard.collector.inventory import build_inventory, host_address, model_paths
from dt_catgard.config import GeneratorCfg
from dt_catgard.topology import Topology

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STAND = os.path.join(REPO, "stand")
STAND_PY = [os.path.join(dp, f) for dp, _, fs in os.walk(STAND) for f in fs if f.endswith(".py")]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod          # dataclasses look the module up while the class is created
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def common():
    return _load("dtcg_common", os.path.join(STAND, "ryu_app", "dtcg_common.py"))


@pytest.fixture(scope="module")
def mn_modules():
    """Import the Mininet scripts without Mininet: they import mininet only inside functions."""
    d = os.path.join(STAND, "mininet")
    sys.path.insert(0, d)
    names = ("traffic", "attacks", "topo", "run_scenario")
    try:
        mods = {}
        for n in names:
            mods[n] = _load(n, os.path.join(d, n + ".py"))
        assert "mininet" not in sys.modules
        yield mods
    finally:
        sys.path.remove(d)
        for n in names:
            sys.modules.pop(n, None)


@pytest.mark.parametrize("path", STAND_PY, ids=[os.path.relpath(p, REPO) for p in STAND_PY])
def test_stand_scripts_compile(path, tmp_path):
    py_compile.compile(path, cfile=str(tmp_path / "x.pyc"), doraise=True)


def test_stand_files_present():
    for rel in ("ryu_app/dtcg_ryu.py", "ryu_app/dtcg_common.py", "mininet/topo.py", "mininet/traffic.py",
                "mininet/flowgen.py", "mininet/attacks.py", "mininet/run_scenario.py", "scripts/check_env.sh"):
        assert os.path.exists(os.path.join(STAND, rel)), rel


def test_ryu_app_is_standalone():
    import ast
    src = ""
    for f in ("dtcg_ryu.py", "dtcg_common.py"):
        text = open(os.path.join(STAND, "ryu_app", f)).read()
        src += text
        for n in ast.walk(ast.parse(text)):
            mods = [a.name for a in n.names] if isinstance(n, ast.Import) else \
                [n.module or ""] if isinstance(n, ast.ImportFrom) else []
            assert not any(m.startswith("dt_catgard") for m in mods), (f, mods)
    # Python 3.9 syntax only (the Ryu venv): no match statements / PEP 604 unions at runtime
    for f in ("dtcg_ryu.py", "dtcg_common.py"):
        ast.parse(open(os.path.join(STAND, "ryu_app", f)).read(), feature_version=(3, 9))
    for route in ('"/dtcg/policy", methods=["POST"]', '"/dtcg/rollback", methods=["POST"]',
                  '"/dtcg/state", methods=["GET"]'):
        assert route in src


def test_common_copy_agrees_with_collector(common):
    for kind in (S.KIND_BASELINE, S.KIND_REACTIVE, S.KIND_POLICY):
        assert common.make_cookie(kind, 77) == S.make_cookie(kind, 77)
    assert common.policy_cookie(5, 3) == S.policy_cookie(5, 3)
    assert common.policy_version_of(S.policy_cookie(5, 3)) == 5
    for ing in (True, False):
        c = common.reactive_cookie(123, ing)
        assert c == S.reactive_cookie(123, ing)
        assert S.is_reactive(c) and S.is_reactive_ingress(c) == ing
    m = {"eth_type": 2048, "ipv4_dst": ("10.0.0.0", "255.255.255.0"), "tcp_dst": 22, "in_port": 1}
    assert common.rule_signature("s1", m, 100, ["output:2"]) == S.rule_signature("s1", m, 100, ["output:2"])
    assert common.rule_signature("s1", {}, 0, []) == S.rule_signature("s1", {}, 0, [])
    sigs = ["a", "c", "b"]
    assert common.signatures_digest(sigs) == S.signatures_digest(sigs)
    text = json.dumps({"seq": 9, "x": "y" * 100000})
    assert common.encode_datagrams(text, 9, chunk=7000) == S.encode_datagrams(text, 9, chunk=7000)
    ra = S.Reassembler()
    out = [ra.feed(d) for d in common.encode_datagrams(text, 9, chunk=7000)]
    assert out[-1] == text and all(o is None for o in out[:-1])
    # uncompressed chunks (collector on the same machine), interleaved with compressed ones
    raw = common.encode_datagrams(text, 10, chunk=7000, compress=False)
    assert raw == S.encode_datagrams(text, 10, chunk=7000, compress=False)
    assert raw[0][:4] == S.WIRE_MAGIC_RAW and sum(len(d) for d in raw) > len(text)
    zipped = common.encode_datagrams(text, 11, chunk=7000)
    ra = S.Reassembler()
    out = [ra.feed(d) for pair in zip(raw, zipped + [None] * len(raw)) for d in pair if d is not None]
    assert sorted(o for o in out if o is not None) == [text, text]
    assert common.SNAPSHOT_FORMAT == S.SNAPSHOT_FORMAT and common.SNAPSHOT_FORMAT_BIN == S.SNAPSHOT_FORMAT_BIN
    for i in (1, 6, 250, 251, 600):
        assert common.host_address(i) == host_address(i)


def test_inventory_contents():
    topo = Topology.fig3_1()
    inv = build_inventory(topo)
    assert inv["tcam_capacity"] == GeneratorCfg().tcam_capacity
    assert inv["switches"]["s2"]["ports"] == {"1": "h3", "2": "h4", "3": "s1", "4": "s3"}
    assert inv["hosts"]["h6"] == {"ip": "10.0.0.6", "mac": "00:00:00:00:00:06", "switch": "s3", "port": 2}
    assert [(l["src"], l["src_port"], l["dst"], l["dst_port"]) for l in inv["links"]] == \
        [("s1", 3, "s2", 3), ("s2", 4, "s3", 3)]
    assert inv["protected"] == [{"host": "h6", "tcp_dst": 22, "allow_from": ["h5"]},
                                {"host": "h4", "tcp_dst": 3306, "allow_from": ["h3"]},
                                {"host": "h2", "tcp_dst": 5432, "allow_from": ["h1"]}]
    assert inv["links"][0]["bw_mbps"] == pytest.approx(1000.0)            # core links 1 Gbit/s
    hl = [l for l in topo.links if l.u == "h1"][0]
    assert hl.capacity_bps == pytest.approx(1e8)                          # host links 100 Mbit/s


def test_inventory_paths_are_the_model_paths():
    # fig. 3.1 has no equal-cost paths: the same as the shortest path with the first switch in name order
    assert build_inventory(Topology.fig3_1())["paths"]["s1"]["s3"] == ["s1", "s2", "s3"]
    for topo in (Topology.scaled(10, 50), Topology.scaled(25, 150)):
        paths = model_paths(topo)
        sw = topo.switches
        assert sorted(paths) == sorted(sw) and all(len(paths[a]) == len(sw) - 1 for a in sw)
        g = topo.data_graph()
        for a in sw:
            for b, p in paths[a].items():
                assert p[0] == a and p[-1] == b and all(g.has_edge(u, v) for u, v in zip(p[:-1], p[1:]))
        # every pair of hosts: the switches of the path the twin and the synthetic generator use
        for x in topo.hosts:
            for y in topo.hosts:
                sx, sy = topo.attached_switch(x), topo.attached_switch(y)
                if sx != sy:
                    assert paths[sx][sy] == topo.path(x, y)[1:-1]
    # scaled_10x50: flows between edge switches cross both cores, half each
    paths = model_paths(Topology.scaled(10, 50))
    cores = [p[1] for a in paths for b, p in paths[a].items() if len(p) == 3]
    assert len(cores) == 56 and cores.count("s1") == cores.count("s2") == 28


def test_topo_helpers(mn_modules):
    topo_mod = mn_modules["topo"]
    assert topo_mod.link_params(1e8, 0.5) == {"bw": 100.0, "delay": "0.5ms"}
    assert topo_mod.link_params(1e10, 1.0)["bw"] == 1000.0                # Mininet tc cap
    cmds = topo_mod.ovs_flow_limit_cmds("s1", 20000)
    assert len(cmds) == 2
    assert "flow_limit=20000" in cmds[0] and "overflow_policy=refuse" in cmds[0]
    assert "flow_tables:1=@ft_s1_1" in cmds[1]


def test_controller_protection(mn_modules, monkeypatch):
    topo_mod = mn_modules["topo"]
    for k in ("DTCG_PIN_RATE_LIMIT", "DTCG_PIN_BURST_LIMIT", "DTCG_INACTIVITY_PROBE_MS"):
        monkeypatch.delenv(k, raising=False)
    assert topo_mod.controller_protection() == {"rate_limit": 500, "burst_limit": 125, "inactivity_probe_ms": 30000}
    assert topo_mod.controller_settings(500, 125, 30000) == [
        "inactivity_probe=30000", "controller_rate_limit=500", "controller_burst_limit=125"]
    assert topo_mod.controller_settings(50, 10, 500) == [                 # OVS minimums
        "inactivity_probe=1000", "controller_rate_limit=100", "controller_burst_limit=25"]
    assert topo_mod.controller_settings(0, 125, 0) == []                  # 0 = off
    monkeypatch.setenv("DTCG_PIN_RATE_LIMIT", "0")
    monkeypatch.setenv("DTCG_INACTIVITY_PROBE_MS", "x")                    # unparsable -> default
    assert topo_mod.controller_protection() == {"rate_limit": 0, "burst_limit": 125, "inactivity_probe_ms": 30000}

    calls = []
    ctl = {"s1": "[0b6e7f3a-0000-4000-8000-000000000001]\n", "s2": "[]\n"}
    out = topo_mod.protect_controller(["s1"], {"rate_limit": 500, "burst_limit": 125, "inactivity_probe_ms": 30000},
                                      check_output=lambda cmd: ctl[cmd[3]].encode(), run=calls.append)
    assert out["rate_limit"] == 500
    assert calls == [["ovs-vsctl", "set", "Controller", "0b6e7f3a-0000-4000-8000-000000000001",
                      "inactivity_probe=30000", "controller_rate_limit=500", "controller_burst_limit=125"]]
    with pytest.raises(RuntimeError):                                      # bridge without a controller
        topo_mod.protect_controller(["s2"], {"rate_limit": 500, "burst_limit": 125, "inactivity_probe_ms": 0},
                                    check_output=lambda cmd: ctl[cmd[3]], run=calls.append)
    calls.clear()                                                          # everything off: no ovs-vsctl at all
    topo_mod.protect_controller(["s1"], {"rate_limit": 0, "burst_limit": 0, "inactivity_probe_ms": 0},
                                check_output=lambda cmd: 1 / 0, run=calls.append)
    assert calls == []


def test_traffic_schedule_is_seeded_poisson(mn_modules):
    tr = mn_modules["traffic"]
    hosts = ["h%d" % i for i in range(1, 7)]
    a = tr.make_schedule(hosts, 600.0, 50.0, 10.0, seed=3)
    b = tr.make_schedule(hosts, 600.0, 50.0, 10.0, seed=3)
    c = tr.make_schedule(hosts, 600.0, 50.0, 10.0, seed=4)
    assert a == b and a != c
    assert len(a) == pytest.approx(50.0 * 600.0, rel=0.05)              # Poisson count ~ λT
    gaps = [y.start - x.start for x, y in zip(a, a[1:])]
    assert sum(gaps) / len(gaps) == pytest.approx(1 / 50.0, rel=0.05)   # exponential inter-arrivals
    assert all(f.src != f.dst for f in a)
    durs = [f.duration for f in a]
    assert sum(durs) / len(durs) == pytest.approx(10.0, rel=0.15)        # lognormal with the given mean
    assert {f.kind for f in a} == {"tcp", "udp", "http", "ping"}
    for f in a[:50]:
        assert "10.0.0.2" in tr.command_for(f, "10.0.0.2")
    assert tr.ranges_for(3, 6) == ((50.0, 100.0), (5.0, 30.0))
    assert tr.ranges_for(100, 600)[0] == (300.0, 700.0)
    inv = build_inventory(Topology.fig3_1())
    per = tr.per_host_schedules(a[:200], inv)
    assert sum(len(v) for v in per.values()) == 200
    f0 = a[0]
    assert per[f0.src][0]["dst"] == inv["hosts"][f0.dst]["ip"]
    assert per[f0.src][0]["rate_bps"] == pytest.approx(f0.rate_mbps * 1e6)


def test_flowgen_bucket(mn_modules):
    fg = _load("flowgen", os.path.join(STAND, "mininet", "flowgen.py"))
    b = fg.Bucket(8000.0, 0.0)                 # 1000 B/s
    assert b.take(0.1, 1448) == 0              # 100 B < chunk, < SEND_EVERY_S
    assert b.take(0.2, 1448) == 200            # flushed after SEND_EVERY_S
    assert b.take(1.7, 1448) == 1500           # a full chunk accumulated
    sys.modules.pop("flowgen", None)


def test_flowgen_agent_on_loopback(tmp_path):
    """Run two real agents on 127.0.0.1 (different ports): tcp, udp and http flows reach the sinks."""
    import subprocess
    import time
    fg = os.path.join(STAND, "mininet", "flowgen.py")
    sched = [{"start": 0.1, "duration": 1.0, "dst": "127.0.0.1", "kind": "tcp", "rate_bps": 400000.0},
             {"start": 0.1, "duration": 1.0, "dst": "127.0.0.1", "kind": "udp", "rate_bps": 200000.0},
             {"start": 0.1, "duration": 1.5, "dst": "127.0.0.1", "kind": "http", "rate_bps": 0.0}]
    (tmp_path / "s.json").write_text(json.dumps(sched))
    t0 = time.time() + 0.8
    ports = ["--tcp-port", "25001", "--udp-port", "25002", "--http-port", "28000"]
    sink = subprocess.Popen([sys.executable, fg, "--bind", "127.0.0.1", "--until", "%f" % (t0 + 3.0),
                             "--stats", str(tmp_path / "sink.json")] + ports)
    src = subprocess.Popen([sys.executable, fg, "--bind", "127.0.0.2", "--schedule", str(tmp_path / "s.json"),
                            "--t0", "%f" % t0, "--until", "%f" % (t0 + 2.5), "--stats", str(tmp_path / "src.json"),
                            "--tcp-port", "25001", "--udp-port", "25002", "--http-port", "28000"])
    try:
        assert src.wait(timeout=20) == 0 and sink.wait(timeout=20) == 0
    finally:
        for p in (src, sink):
            if p.poll() is None:
                p.kill()
    s_src = json.loads((tmp_path / "src.json").read_text())
    s_sink = json.loads((tmp_path / "sink.json").read_text())
    assert s_src["started"] == {"tcp": 1, "udp": 1, "http": 1} and not s_src["failed"]
    assert 30000 <= s_sink["sink"]["tcp_bytes"] <= 60000        # ~400 kbit/s for 1 s = 50 kB
    assert 15000 <= s_sink["sink"]["udp_bytes"] <= 30000        # ~25 kB
    assert s_sink["sink"]["http_requests"] >= 2
    assert s_src["sent_bytes"]["http_responses"] >= 2


def test_attack_plans(mn_modules):
    at = mn_modules["attacks"]
    inv = json.loads(json.dumps(build_inventory(Topology.fig3_1())))
    for cls in at.ATTACK_CLASSES:
        for kind in at.KINDS[cls]:
            e1 = at.plan_episode(cls, inv, random.Random(7), 30.0, kind=kind)
            e2 = at.plan_episode(cls, inv, random.Random(7), 30.0, kind=kind)
            assert e1 == e2 and e1.cls == cls and e1.params["kind"] == kind
            lines = at.episode_commands(e1, inv, 7001)
            assert lines, (cls, kind)
            if e1.victim is not None:
                assert e1.victim not in e1.attackers
    ddos = at.plan_episode("DDoS", inv, random.Random(1), 30.0, kind="syn")
    assert 1 <= len(ddos.attackers) <= 3 and "hping3 -S" in at.hping_cmd(ddos, "10.0.0.6")
    fixed = at.plan_episode("DDoS", inv, random.Random(1), 30.0, kind="udp_fixed")
    assert " -k -s %d " % fixed.params["sports"][0] in at.hping_cmd(fixed, "10.0.0.6", 0)
    refl = at.plan_episode("DDoS", inv, random.Random(2), 30.0, kind="reflection")
    assert refl.victim not in refl.params["reflectors"] and refl.attackers[0] not in refl.params["reflectors"]
    assert any("reflect-req" in line and "--victim-ip %s" % inv["hosts"][refl.victim]["ip"] in line
               for line in at.episode_commands(refl, inv, 1))
    sat = at.plan_episode("FlowTableSaturation", inv, random.Random(2), 30.0, kind="burst")
    assert "-p ++1024" in at.hping_cmd(sat, "10.0.0.3")
    keep = at.plan_episode("FlowTableSaturation", inv, random.Random(2), 30.0, kind="keepalive")
    assert 8000 <= keep.params["max_flows"] <= 25000 and keep.params["refresh_s"] < 10   # < idle timeout
    cpf = at.plan_episode("ControlPlaneFlood", inv, random.Random(4), 30.0, kind="unknown_dst")
    assert cpf.victim is None and cpf.params["net"] == at.UNKNOWN_NET
    # policy violations: rules at the right switch, removed strictly at the end
    services = {(p["host"], p["tcp_dst"]) for p in inv["protected"]}
    pv = at.plan_episode("PolicyViolation", inv, random.Random(3), 30.0, kind="acl_bypass")
    assert (pv.victim, pv.params["port"]) in services and pv.attackers[0] != pv.victim
    svc = next(p for p in inv["protected"] if p["host"] == pv.victim)
    assert pv.attackers[0] not in svc["allow_from"]
    add, shadow = at.pv_flow_cmds(pv, inv)
    assert add[:4] == ["ovs-ofctl", "-O", "OpenFlow13", "add-flow"] and "priority=30010" in add[-1]
    assert "tp_dst=%d" % pv.params["port"] in add[-1] and add[-2] == inv["hosts"][pv.victim]["switch"]
    assert "priority=30000" in shadow[-1] and ",ip," in shadow[-1]
    dels = at.pv_del_cmds(pv, inv)
    assert len(dels) == 2 and all("--strict" in d and "actions" not in d[-1] and "cookie" not in d[-1] for d in dels)
    tun = at.plan_episode("PolicyViolation", inv, random.Random(5), 30.0, kind="rewrite_tunnel")
    fwd, rev = at.pv_flow_cmds(tun, inv)
    assert "tp_dst=%d" % tun.params["via_port"] in fwd[-1] and "set_field:%d->tcp_dst" % tun.params["port"] in fwd[-1]
    assert "set_field:%d->tcp_src" % tun.params["via_port"] in rev[-1] and rev[-1].endswith("goto_table:1")
    assert "priority=30005" in fwd[-1]
    for mode in ("delete", "modify"):
        t = at.plan_episode("PolicyViolation", inv, random.Random(6), 30.0, kind="acl_tamper")
        t.params["mode"] = mode
        cmds = at.pv_tamper_cmds(t, inv, "0x1234")
        assert cmds["attack"][0][3:5] == ["--strict", "del-flows" if mode == "delete" else "mod-flows"]
        if mode == "delete":
            assert "cookie=0x1234" in cmds["restore"][0][-1] and cmds["restore"][0][-1].endswith("actions=drop")
        else:
            assert cmds["restore"][0][-1].endswith("actions=drop") and "goto_table:1" in cmds["attack"][0][-1]
    mir = at.plan_episode("PolicyViolation", inv, random.Random(7), 30.0, kind="mirror")
    assert inv["hosts"][mir.attackers[0]]["switch"] == inv["hosts"][mir.victim]["switch"]
    assert all("priority=20000" in c[-1] and "goto_table:1" in c[-1] for c in at.pv_flow_cmds(mir, inv))
    hij = at.plan_episode("PolicyViolation", inv, random.Random(8), 30.0, kind="hijack")
    to_m, from_m = at.pv_flow_cmds(hij, inv)
    m, v = inv["hosts"][hij.attackers[0]], inv["hosts"][hij.victim]
    assert "set_field:%s->ip_dst" % m["ip"] in to_m[-1] and "set_field:%s->ip_src" % v["ip"] in from_m[-1]
    bh = at.plan_episode("PolicyViolation", inv, random.Random(9), 30.0, kind="blackhole")
    assert bh.attackers == [] and at.pv_flow_cmds(bh, inv)[0][-1].endswith("actions=drop")
    assert at.parse_cookie(" cookie=0x5, duration=1s, table=0, priority=30001,tcp,nw_src=10.0.0.5 actions=goto_table:1\n"
                           " cookie=0x7, duration=1s, table=0, priority=30000,tcp,nw_dst=10.0.0.6 actions=drop", 30000) == "0x7"


def test_attack_kinds_balanced_over_a_series(mn_modules):
    at = mn_modules["attacks"]
    rs = mn_modules["run_scenario"]
    gen = GeneratorCfg()
    counts = {}
    for seed in range(1, 37):
        occ = {}
        for cls, _, _ in rs.plan_run(900.0, gen.warmup_s, seed, tuple(gen.normal_gap_s), tuple(gen.attack_duration_s)):
            k = at.kind_for(cls, seed, occ.get(cls, 0))
            occ[cls] = occ.get(cls, 0) + 1
            counts[(cls, k)] = counts.get((cls, k), 0) + 1
    for cls in at.ATTACK_CLASSES:
        n = [counts.get((cls, k), 0) for k in at.KINDS[cls]]
        assert min(n) > 0 and max(n) - min(n) <= max(3, 0.35 * max(n)), (cls, n)


def test_run_plan_and_checks(mn_modules):
    rs = mn_modules["run_scenario"]
    plan = rs.plan_run(1200.0, 30.0, seed=5)
    assert plan == rs.plan_run(1200.0, 30.0, seed=5)
    assert plan[0][1] >= 30.0 + 30.0
    for (c, t, d), (_, t2, _) in zip(plan, plan[1:]):
        assert 20.0 <= d <= 60.0 and 30.0 <= t2 - (t + d) <= 90.0 + 1e-6
    assert plan[-1][1] + plan[-1][2] <= 1195.0
    first4 = [c for c, _, _ in plan[:4]]
    assert sorted(first4) == sorted(["DDoS", "FlowTableSaturation", "ControlPlaneFlood", "PolicyViolation"])
    assert rs.align_to_grid(12.34) == pytest.approx(12.4)
    inv = build_inventory(Topology.fig3_1())
    state = {"switches": {s: {"connected": True} for s in ("s1", "s2", "s3")},
             "links": [["s1", 3, "s2", 3], ["s2", 3, "s1", 3], ["s2", 4, "s3", 3], ["s3", 3, "s2", 4]]}
    assert rs.topology_matches(state, inv) == (True, "ok")
    state["switches"]["s3"]["connected"] = False
    ok, why = rs.topology_matches(state, inv)
    assert not ok and "s3" in why
    state["switches"]["s3"]["connected"] = True
    state["links"] = state["links"][:2]
    ok, why = rs.topology_matches(state, inv)
    assert not ok and "mismatch" in why


def test_initial_state_check(mn_modules, tmp_path):
    rs = mn_modules["run_scenario"]
    topo = Topology.fig3_1()
    inv = build_inventory(topo)
    p = tmp_path / "run.jsonl"
    with open(p, "w") as fh:
        for k in range(30):
            nv = [[0.0] * 16 for _ in range(topo.n_nodes)]
            if k < 15:
                nv[3][10] = None               # s3 missing
            fh.write(json.dumps({"timestamp": 100.0 + k * 0.1, "node_values": nv}) + "\n")
    ok, why = rs.initial_state_formed(str(p), 100.0, inv)
    assert not ok and "15" in why
    with open(p, "a") as fh:
        for k in range(30, 40):
            fh.write(json.dumps({"timestamp": 100.0 + k * 0.1, "node_values": [[0.0] * 16] * topo.n_nodes}) + "\n")
    assert rs.initial_state_formed(str(p), 100.0, inv) == (True, "ok")


def test_qdisc_parser_without_ryu():
    """The tc parser of the Ryu app is a plain method: test it on a stub instance."""
    src = open(os.path.join(STAND, "ryu_app", "dtcg_ryu.py")).read()
    start = src.index("    _QDISC_DEV")
    end = src.index("    def _qdisc_loop")
    ns = {}
    exec("import re\nclass P(object):\n" + src[start:end], ns)
    text = """qdisc htb 5: dev s1-eth1 root refcnt 2 r2q 10 default 0x1 direct_packets_stat 0
 Sent 1200 bytes 12 pkt (dropped 3, overlimits 0 requeues 0)
 backlog 0b 0p requeues 0
qdisc netem 10: dev s1-eth1 parent 5:1 limit 1000 delay 500us
 Sent 1200 bytes 12 pkt (dropped 7, overlimits 0 requeues 0)
 backlog 3028b 17p requeues 0
qdisc noqueue 0: dev lo root refcnt 2
 Sent 0 bytes 0 pkt (dropped 0, overlimits 0 requeues 0)
"""
    out = ns["P"]().parse_qdisc(text)
    assert out == {("s1", 1): (17, 7)}


def test_attackgen_frames():
    sys.path.insert(0, os.path.join(STAND, "mininet"))
    try:
        ag = _load("attackgen", os.path.join(STAND, "mininet", "attackgen.py"))
    finally:
        sys.path.remove(os.path.join(STAND, "mininet"))
        sys.modules.pop("attackgen", None)
    import struct
    f = ag.ipv4_udp_frame(b"\x02" * 6, b"\x00" * 6, "10.0.0.3", "10.0.201.7", 1234, 53, b"\x00" * 10, ident=5)
    assert len(f) == 14 + 20 + 8 + 10 and f[12:14] == b"\x08\x00"
    ip = f[14:34]
    assert ag.ip_checksum(ip[:10] + b"\x00\x00" + ip[12:]) == struct.unpack("!H", ip[10:12])[0]
    words = sum(struct.unpack("!10H", ip))
    assert (words + (words >> 16)) & 0xFFFF == 0xFFFF              # a valid header sums to 0xFFFF
    assert struct.unpack("!HH", f[34:38]) == (1234, 53)
    a = ag.arp_request_frame(b"\x00\x00\x00\x00\x00\x03", "10.0.0.3", "10.0.0.99")
    assert a[:6] == b"\xff" * 6 and a[12:14] == b"\x08\x06" and len(a) == 42
    import random as _r
    rng = _r.Random(1)
    for _ in range(50):
        addr = ag.random_ip(rng, "10.0.200.0/21")
        assert addr.startswith("10.0.20") and addr not in ("10.0.200.0", "10.0.207.255")
    p = ag.Pacer(1000.0, t0=0.0)
    assert p.due(0.5) == 500
    p.sent = 400
    assert p.due(0.5) == 100


def test_background_scale(mn_modules):
    tr = mn_modules["traffic"]
    light = tr.background_scale(50.0, 5.0, 6, 1e8)
    assert light["rate_scale"] == 1.0
    heavy = tr.background_scale(97.8, 28.7, 6, 1e8)
    assert 0.3 < heavy["rate_scale"] < 0.4                          # 150 Mbit/s expected -> 50 Mbit/s
    assert abs(heavy["expected_host_load_mbps"] * heavy["rate_scale"] - 50.0) < 0.5
    assert tr.background_scale(97.8, 28.7, 50, 1e9)["rate_scale"] == 1.0
    a = tr.make_schedule(["h1", "h2", "h3"], 60.0, 20.0, 10.0, seed=4)
    b = tr.make_schedule(["h1", "h2", "h3"], 60.0, 20.0, 10.0, seed=4, rate_scale=0.5)
    assert [(x.start, x.kind, x.src, x.dst) for x in a] == [(x.start, x.kind, x.src, x.dst) for x in b]
    for x, y in zip(a, b):
        if x.kind in ("tcp", "udp", "http"):
            assert abs(y.rate_mbps - 0.5 * x.rate_mbps) < 1e-3
    http = [x for x in a if x.kind == "http"]
    assert http and abs(http[0].rate_mbps - 0.16) < 1e-9              # 20 kB per second


def test_ryu_meter_burst_matches_the_twin():
    """The Ryu app gives a policy meter the token-bucket depth the twin's evaluator assumes for a meter."""
    import re
    from dt_catgard.response.evaluator import METER_BURST_S
    text = open(os.path.join(STAND, "ryu_app", "dtcg_ryu.py"), encoding="utf-8").read()
    m = re.search(r"^METER_BURST_S = ([0-9.]+)", text, re.M)
    assert m and float(m.group(1)) == METER_BURST_S
    assert "OFPMF_PKTPS | ofp.OFPMF_BURST" in text


def test_stress_variants_of_the_attack_kinds(mn_modules):
    """Series v2x: a suffix _k<n> / _r<n> asks for n attackers / reflectors; plain kinds draw the same episodes."""
    at = mn_modules["attacks"]
    inv = json.loads(json.dumps(build_inventory(Topology.fig3_1())))
    assert at.parse_kind("burst_k2") == ("burst", 2, None) and at.parse_kind("reflection_r4") == ("reflection", None, 4)
    assert at.parse_kind("syn_spoof_k4") == ("syn_spoof", 4, None) and at.parse_kind("syn_spoof") == ("syn_spoof", None, None)
    plain = at.plan_episode("FlowTableSaturation", inv, random.Random(5), 30.0, kind="burst")
    assert len(plain.attackers) == 1 and "variant" not in plain.params and "targets_by" not in plain.params
    for k in (2, 3):
        for base in ("burst", "keepalive"):
            ep = at.plan_episode("FlowTableSaturation", inv, random.Random(5), 30.0, kind=f"{base}_k{k}")
            assert len(ep.attackers) == k and len(set(ep.attackers)) == k
            assert ep.params["kind"] == base and ep.params["variant"] == f"{base}_k{k}"
            by = ep.params["targets_by"]
            assert set(by) == set(ep.attackers) and all(t not in ep.attackers for ts in by.values() for t in ts)
            assert ep.victim == by[ep.attackers[0]][0] and set(ep.params["targets"]) == {t for ts in by.values() for t in ts}
            lines = at.episode_commands(ep, inv, 7001)
            assert sum(1 for l in lines if l.split(":")[0].strip() in ep.attackers) >= k
            if base == "burst":
                assert all("hping3" in l for l in lines)
            else:
                assert all("keepalive" in l for l in lines) and len(lines) == k
    refl = at.plan_episode("DDoS", inv, random.Random(2), 30.0, kind="reflection_r4")
    assert len(refl.params["reflectors"]) == 4 and refl.params["kind"] == "reflection" and refl.victim not in refl.params["reflectors"]
    spoof = at.plan_episode("DDoS", inv, random.Random(2), 30.0, kind="syn_spoof_k4")
    assert len(spoof.attackers) == 4 and spoof.params["kind"] == "syn_spoof" and spoof.victim not in spoof.attackers
    cpf = at.plan_episode("ControlPlaneFlood", inv, random.Random(2), 30.0, kind="unknown_dst_k3")
    assert len(cpf.attackers) == 3 and cpf.params["kind"] == "unknown_dst"
    with pytest.raises(ValueError):
        at.plan_episode("DDoS", inv, random.Random(2), 30.0, kind="nosuch_k2")
    # the kinds of the recorded series are untouched
    assert all("_k" not in k and "_r" not in k for ks in at.KINDS.values() for k in ks)
