import json
import math

import numpy as np

from dt_catgard.config import Config
from dt_catgard.data.stand import build_from_recording, labels_from_scenario
from dt_catgard.schema import CLASSES, N_EDGE_FEATURES, N_NODE_FEATURES
from dt_catgard.topology import Topology


def test_labels_from_scenario_intervals():
    events = [dict(event="run_start", t=100.0), dict(event="warmup_end", t=130.0),
              dict(event="attack_start", t=140.0, **{"class": "DDoS"}),
              dict(event="attack_end", t=150.0, **{"class": "DDoS"})]
    tick_end = 100.0 + 0.1 * np.arange(1, 600)
    lab = labels_from_scenario(events, tick_end)
    assert lab[(tick_end >= 140) & (tick_end < 150)].tolist() == [CLASSES.index("DDoS")] * int(
        ((tick_end >= 140) & (tick_end < 150)).sum())
    assert (lab[tick_end < 140] == 0).all() and (lab[tick_end >= 150] == 0).all()


def test_build_from_recording(tmp_path):
    topo = Topology.fig3_1()
    t0 = 1_700_000_000.0
    tel = tmp_path / "run.jsonl"
    with tel.open("w") as fh:
        for k in range(400):
            nv = np.ones((topo.n_nodes, N_NODE_FEATURES)).tolist()
            ev = np.ones((topo.n_edges, N_EDGE_FEATURES)).tolist()
            ev[0][0] = None
            fh.write(json.dumps(dict(seq=k, tick=k, timestamp=t0 + (k + 1) * 0.1, received_at=t0 + (k + 1) * 0.1 + 0.003,
                                     node_values=nv, edge_values=ev)) + "\n")
    sc = tmp_path / "scenario.jsonl"
    with sc.open("w") as fh:
        for e in (dict(event="run_start", t=t0), dict(event="warmup_end", t=t0 + 10.0),
                  dict(event="attack_start", t=t0 + 20.0, **{"class": "ControlPlaneFlood"}),
                  dict(event="attack_end", t=t0 + 30.0, **{"class": "ControlPlaneFlood"}),
                  dict(event="run_end", t=t0 + 40.0)):
            fh.write(json.dumps(e) + "\n")
    ds = build_from_recording(Config(), str(tel), str(sc), "fig3_1", str(tmp_path / "ds"), log=lambda *_: None)
    assert ds.n_ticks == 400 - 99            # ticks ending before warm-up end are dropped
    assert (ds.labels == CLASSES.index("ControlPlaneFlood")).sum() == 100
    assert ds.freshness.min() > 0.9


def _write_run(d, t0, delay_s=0.003, n=400, attack=("ControlPlaneFlood", 20.0, 30.0), end=True, bump=None):
    """A recorded run: n telemetry messages (all ones; `bump(k, nv, ev)` may change them) and a
    scenario log with one attack episode."""
    topo = Topology.fig3_1()
    d.mkdir(parents=True, exist_ok=True)
    with (d / "run.jsonl").open("w") as fh:
        for k in range(n):
            nv = np.ones((topo.n_nodes, N_NODE_FEATURES))
            ev = np.ones((topo.n_edges, N_EDGE_FEATURES))
            if bump is not None:
                bump(k, nv, ev)
            fh.write(json.dumps(dict(seq=k, tick=k, timestamp=t0 + (k + 1) * 0.1,
                                     received_at=t0 + (k + 1) * 0.1 + delay_s,
                                     node_values=nv.tolist(), edge_values=ev.tolist())) + "\n")
    cls, a, b = attack
    events = [dict(event="run_start", t=t0), dict(event="warmup_end", t=t0 + 10.0),
              dict(event="attack_start", t=t0 + a, **{"class": cls}), dict(event="attack_end", t=t0 + b, **{"class": cls})]
    if end:
        events.append(dict(event="run_end", t=t0 + 40.0))
    with (d / "scenario.jsonl").open("w") as fh:
        for e in events:
            fh.write(json.dumps(e) + "\n")


def test_check_recording_signature_and_deadline(tmp_path):
    from dt_catgard.data.check import check_recording
    from dt_catgard.schema import NODE_INDEX
    topo = Topology.fig3_1()
    ci = topo.index[topo.controller]
    t0 = 1_700_000_000.0

    def bump(k, nv, ev):        # Packet-In rate of the controller x5 during the attack (ticks 200..299)
        if 200 <= k < 300:
            nv[ci, NODE_INDEX["packet_in_rate"]] = 5.0

    _write_run(tmp_path / "ok", t0, bump=bump)
    rep = check_recording(Config(), str(tmp_path / "ok" / "run.jsonl"), str(tmp_path / "ok" / "scenario.jsonl"),
                          log=lambda *_: None)
    assert rep["verdict"] != "FAIL" and rep["twin"]["missing_share"] == 0.0
    assert rep["message_delay_ms"]["late_share"] == 0.0
    rows = {r["feature"]: r for r in rep["attack_signatures"]["ControlPlaneFlood"]}
    assert rows["packet_in_rate"]["moved"] and not rows["cpu_util"]["moved"]
    # every message 120 ms after its tick end: past the 50 ms deadline -> FAIL with the reason
    _write_run(tmp_path / "late", t0, delay_s=0.12)
    rep = check_recording(Config(), str(tmp_path / "late" / "run.jsonl"), str(tmp_path / "late" / "scenario.jsonl"),
                          log=lambda *_: None)
    assert rep["verdict"] == "FAIL" and rep["message_delay_ms"]["late_share"] == 1.0
    assert any("deadline" in e for e in rep["errors"])


def test_build_from_runs_skips_unusable_runs(tmp_path):
    from dt_catgard.data.stand import build_from_runs
    t0 = 1_700_000_000.0
    _write_run(tmp_path / "r01", t0)
    _write_run(tmp_path / "r02", t0 + 1000.0, attack=("DDoS", 15.0, 25.0))
    _write_run(tmp_path / "r03", t0 + 2000.0, end=False)                      # interrupted: no run_end
    _write_run(tmp_path / "r04", t0 + 3000.0)
    (tmp_path / "r04" / "check.json").write_text(json.dumps(dict(verdict="FAIL", errors=["x"])))
    logs = []
    ds = build_from_runs(Config(), str(tmp_path), "fig3_1", str(tmp_path / "ds"), log=logs.append)
    assert sorted(np.unique(ds.run_id).tolist()) == [0, 1]
    assert (ds.labels == CLASSES.index("DDoS")).sum() == 100
    assert any("r03" in m for m in logs) and any("r04" in m and "FAIL" in m for m in logs)
    ds = build_from_runs(Config(), str(tmp_path), "fig3_1", None, log=logs.append, include_failed=True)
    assert len(np.unique(ds.run_id)) == 3


def test_check_reports_broken_background_traffic(tmp_path):
    """Agents' stats next to the scenario log: almost all TCP flows failed -> FAIL with the reason."""
    from dt_catgard.data.check import check_recording, traffic_summary
    t0 = 1_700_000_000.0
    _write_run(tmp_path / "r", t0)
    tdir = tmp_path / "r" / "traffic"
    tdir.mkdir()
    (tdir / "stats_h1.json").write_text(json.dumps(dict(started={"tcp": 50, "http": 50, "udp": 10},
                                                        failed={"tcp": 49, "http": 50},
                                                        sent_bytes={"udp": 1000}, sink={"udp_bytes": 0})))
    tr = traffic_summary(str(tdir))
    assert tr["tcp_failed_share"] == 0.99 and tr["udp_delivered_share"] == 0.0
    rep = check_recording(Config(), str(tmp_path / "r" / "run.jsonl"), str(tmp_path / "r" / "scenario.jsonl"),
                          log=lambda *_: None)
    assert rep["verdict"] == "FAIL" and any("TCP / HTTP flows failed" in e for e in rep["errors"])


def test_check_expects_ddos_features_by_kind(tmp_path):
    """An ICMP flood from one host moves the packet rate only; a spoofed SYN flood the source entropy at
    the victim and the failed-handshake share, not the link rates (its packets, a new 5-tuple each, mostly
    stop at the ingress switch: no rule yet, Packet-In rate limit)."""
    from dt_catgard.data.check import check_recording
    t0 = 1_700_000_000.0
    for kind, want in (("icmp", ["packet_rate"]),
                       ("syn_spoof", ["src_entropy", "failed_handshake_share"])):
        d = tmp_path / kind
        _write_run(d, t0, attack=("DDoS", 20.0, 30.0))
        lines = [json.loads(x) for x in (d / "scenario.jsonl").read_text().splitlines()]
        for e in lines:
            if e["event"] == "attack_start":
                e.update(params={"kind": kind}, attacker=["h1"])
        (d / "scenario.jsonl").write_text("".join(json.dumps(e) + "\n" for e in lines))
        rep = check_recording(Config(), str(d / "run.jsonl"), str(d / "scenario.jsonl"), log=lambda *_: None)
        assert [r["feature"] for r in rep["attack_signatures"]["DDoS"]] == want


def test_diagnose_run_script(tmp_path, capsys):
    """stand/scripts/diagnose_run.py: per-class lateness of a recorded run, raw snapshots included."""
    import gzip
    import importlib.util
    import os
    path = os.path.join(os.path.dirname(__file__), "..", "stand", "scripts", "diagnose_run.py")
    spec = importlib.util.spec_from_file_location("diagnose_run", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    t0 = 1_700_000_000.0
    run = tmp_path / "r01"
    # messages on time, except during the attack (ticks 200..299 end at t0+20.1 .. t0+30.0): 120 ms late
    _write_run(run, t0, delay_s=0.003)
    lines = (run / "run.jsonl").read_text().splitlines()
    out = []
    for l in lines:
        m = json.loads(l)
        if t0 + 20.0 <= m["timestamp"] < t0 + 30.0:
            m["received_at"] = m["timestamp"] + 0.12
        out.append(json.dumps(m))
    (run / "run.jsonl").write_text("\n".join(out) + "\n")
    with gzip.open(run / "snapshots.jsonl.gz", "wt") as fh:
        for k in range(400):
            ts = t0 + (k + 1) * 0.1
            fh.write('{"received_at":%r,"snapshot":{"format":"dtcg-snapshot-1","seq":%d,"tick":%d,'
                     '"timestamp":%r,"interval_s":0.1,"collected_at":%r,"switches":[]}}\n'
                     % (ts + 0.02, k, k, ts, ts + 0.01))
    (run / "ryu.log").write_text("dtcg: switch s1 disconnected\n" * 3)
    assert mod.main([str(run)]) == 0
    text = capsys.readouterr().out
    assert "3 disconnected, 0 reconnected" in text
    rows = {l.split()[0]: l.split() for l in text.splitlines() if l.startswith("   ") and l.split()[0] in
            ("Normal", "CPF", "all")}
    assert rows["CPF"][2] == "0%" and rows["CPF"][6] == "100%"          # nothing accepted, all late
    assert rows["Normal"][2] == "100%" and rows["Normal"][3] == "10/10"  # Ryu 10 ms after the grid point


def test_dashboard_state(tmp_path):
    """stand/scripts/dashboard.py: ovs-ofctl lines, attack in progress, last known feature values."""
    import importlib.util
    import os
    path = os.path.join(os.path.dirname(__file__), "..", "stand", "scripts", "dashboard.py")
    spec = importlib.util.spec_from_file_location("dashboard", path)
    D = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(D)
    r = D.parse_flow_line(" cookie=0xd7c6020000000a01, duration=3.4s, table=1, n_packets=12, n_bytes=1234, "
                          "idle_timeout=10, priority=10,tcp,in_port=1,nw_src=10.0.0.1 actions=output:3")
    assert r == dict(table=1, priority=10, match="tcp,in_port=1,nw_src=10.0.0.1", actions="output:3", packets=12,
                     idle=10, cookie="0xd7c6020000000a01")
    assert D.parse_flow_line("OFPST_FLOW reply (OF1.3) (xid=0x2):") is None
    t0 = 1_700_000_000.0
    run = tmp_path / "r01"
    _write_run(run, t0, end=False)
    with (run / "scenario.jsonl").open("a") as fh:     # an attack still going on
        fh.write(json.dumps(dict(event="attack_start", t=t0 + 35.0, attacker=["h4"], victim="h3",
                                 params=dict(kind="syn", rate_pps=5000), **{"class": "DDoS"})) + "\n")
    st = D.State(str(run), "http://127.0.0.1:9", "fig3_1").snapshot("s1")
    assert st["phase"] == "атака" and st["attack"]["attackers"] == ["h4"] and st["attack"]["victim"] == "h3"
    assert "DDoS h4 → h3 (kind=syn, rate_pps=5000)" in st["log"][-1]["text"]
    assert st["ryu"] is None and st["telemetry"]["tick"] == 399
    assert st["telemetry"]["nodes"]["c0"]["packet_in_rate"] == 1.0
    tw = st["twin"]                                     # the twin of the page: every message on time
    assert tw["ok"] and tw["tick"] == 399 and tw["status"] == "ok" and tw["freshness"] == 1.0
    assert tw["automation_allowed"] and tw["initialised"] and tw["live"]
    assert tw["nodes"]["c0"]["status"] == "measured" and tw["nodes"]["c0"]["values"]["packet_in_rate"] == [1.0, 0]
    assert tw["counts"]["ticks"] == 400 - 99 and tw["counts"]["ok"] == 400 - 99 and tw["counts_after_warmup"]


def _dashboard():
    import importlib.util
    import os
    path = os.path.join(os.path.dirname(__file__), "..", "stand", "scripts", "dashboard.py")
    spec = importlib.util.spec_from_file_location("dashboard", path)
    D = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(D)
    return D


def _twin_reference(run, cfg):
    """What the data set gets: dt_catgard.twin.run_twin over the whole recording."""
    from dt_catgard.data.stand import read_messages, read_scenario
    from dt_catgard.twin import run_twin
    t0 = next(e["t"] for e in read_scenario(str(run / "scenario.jsonl")) if e["event"] == "run_start")
    msgs = read_messages(str(run / "run.jsonl"))
    for m in msgs:
        m.timestamp -= t0
        m.received_at -= t0
    return run_twin(Topology.fig3_1(), cfg, msgs, max(m.tick for m in msgs) + 1)


def test_dashboard_twin_late_messages_as_data_set(tmp_path):
    """Messages 300 ms after the tick end (deadline 50 ms): every tick takes the message of three
    ticks earlier (stale), freshness exp(-0.3 / 0.5) = 0.55 < 0.6 blocks automation (table 3.7),
    and the page shows the same ticks as the data set."""
    from dt_catgard.config import TwinCfg
    D = _dashboard()
    t0 = 1_700_000_000.0
    run = tmp_path / "r01"
    _write_run(run, t0, delay_s=0.3)
    st = D.State(str(run), "http://127.0.0.1:9", "fig3_1", twin_cfg=TwinCfg())
    tw = st.snapshot("s1")["twin"]
    ref = _twin_reference(run, TwinCfg())
    assert tw["tick"] == len(ref) - 1 == 399 and not tw["live"]
    assert tw["status"] == "stale" and abs(tw["freshness"] - math.exp(-0.6)) < 1e-3 and not tw["automation_allowed"]
    assert tw["history"]["status"] == "".join(D.STATUS_CHAR[r.status or "missing"] for r in ref[-600:])
    assert tw["history"]["freshness"] == [round(r.freshness, 3) for r in ref[-600:]]
    assert np.array_equal(st.twin.rec.node_x, ref[-1].node_x) and np.array_equal(st.twin.rec.edge_mask, ref[-1].edge_mask)


def test_dashboard_twin_follows_a_growing_run(tmp_path):
    """A run being written (lines cut in the middle, run_end only at the end), followed through
    the directory of the series: tick by tick the same as run_twin over the finished recording."""
    from dt_catgard.config import TwinCfg
    D = _dashboard()
    t0 = 1_700_000_000.0
    src = tmp_path / "src"
    rng = np.random.default_rng(0)
    delays = rng.choice([0.003, 0.04, 0.12, 0.35], size=400)
    _write_run(src, t0, n=400)
    lines = (src / "run.jsonl").read_text().splitlines()
    out = []
    for k, line in enumerate(lines):                    # mixed delays, file order = order of arrival
        d = json.loads(line)
        d["received_at"] = d["timestamp"] + float(delays[k])
        out.append(d)
    out.sort(key=lambda d: d["received_at"])
    last = -1.0
    text = ""
    for d in out:
        if d["tick"] > last:                            # the collector never writes an older tick
            text += json.dumps(d) + "\n"
            last = d["tick"]
    events = (src / "scenario.jsonl").read_text().splitlines()
    series = tmp_path / "s2"
    old, run = series / "r01", series / "r02"
    _write_run(old, t0 - 1000.0, n=50)
    run.mkdir(parents=True)
    (run / "scenario.jsonl").write_text("\n".join(events[:-1]) + "\n")
    st = D.State(str(series), "http://127.0.0.1:9", "fig3_1", twin_cfg=TwinCfg())
    pos = 0
    with (run / "run.jsonl").open("w") as fh:
        while pos < len(text):
            n = int(rng.integers(500, 20000))
            fh.write(text[pos:pos + n])
            fh.flush()
            pos += n
            st._resolved = (-1e9, None)
            s = st.snapshot("s1")
            assert s["run"] == str(run) and s["follows"]
    assert s["twin"]["live"]
    with (run / "scenario.jsonl").open("a") as fh:
        fh.write(events[-1] + "\n")
    tw = st.snapshot("s1")["twin"]
    ref = _twin_reference(run, TwinCfg())
    assert tw["tick"] == len(ref) - 1 and not tw["live"]
    assert tw["history"]["status"] == "".join(D.STATUS_CHAR[r.status or "missing"] for r in ref[-600:])
    assert set(tw["history"]["status"]) >= {"o", "s"}
    assert np.array_equal(st.twin.rec.node_x, ref[-1].node_x)
    assert D.find_latest_run(str(series)) == str(run)


def test_prepare_holds_out_the_later_recordings(tmp_path):
    """data.split.test_from = "r03": runs r03 and later are the test part, r01-r02 train and validate."""
    from dt_catgard.config import load_config
    from dt_catgard.data.stand import build_from_runs
    from dt_catgard.training.runner import prepare
    t0 = 1_700_000_000.0
    for k in range(1, 5):
        _write_run(tmp_path / "s" / f"r{k:02d}", t0 + 1000.0 * k)
    build_from_runs(Config(), str(tmp_path / "s"), "fig3_1", str(tmp_path / "data" / "holdout"), log=lambda *_: None)
    cfg = load_config("configs/stand.yaml", {"paths.data_dir": str(tmp_path / "data"), "paths.runs_dir": str(tmp_path / "runs"),
                                             "data.dataset": "holdout", "data.split.test_from": "r03"})
    prep = prepare(cfg, log=lambda *_: None)
    sp = json.loads((prep.root / "common" / "split.json").read_text())
    assert [p.split("/")[-1] for p in sp["test_run_dirs"]] == ["r03", "r04"] and sp["test_from"] == "r03"
    assert set(prep.ds.run_id[prep.split.test].tolist()) == {2, 3}
    assert set(prep.ds.run_id[np.concatenate([prep.split.train, prep.split.val])].tolist()) == {0, 1}
