"""Receiver (reordering, duplicates, chunks), JSON round trips, scenario labels, service recording."""
import json
import socket

import numpy as np
import pytest

from dt_catgard.collector.labels import ScenarioLog, labels_for_ticks, warmup_mask
from dt_catgard.collector.receiver import (SnapshotBuffer, UdpReceiver, iter_ordered,
                                           message_from_dict, message_to_dict, read_telemetry)
from dt_catgard.collector.service import CollectorService
from dt_catgard.collector.snapshot import (ControllerStats, FlowStat, LinkObs, PolicyState, PortStat,
                                           Reassembler, Snapshot, SwitchStats, TableStat, encode_datagrams,
                                           policy_cookie, reactive_cookie, rule_signature)
from dt_catgard.config import Config
from dt_catgard.data.stand import build_from_recording, labels_from_scenario, read_messages
from dt_catgard.schema import CLASSES, N_EDGE_FEATURES, N_NODE_FEATURES
from dt_catgard.telemetry import TelemetryMessage
from dt_catgard.topology import Topology

TOPO = Topology.fig3_1()
G0 = 17_000_000_000


def mk(seq, n_flows=1):
    flows = [FlowStat(match={"in_port": 1, "eth_type": 2048, "ipv4_src": "10.0.0.1", "ipv4_dst": f"10.0.{i // 250}.{i % 250 + 1}",
                             "ip_proto": 17, "udp_src": 5000 + i, "udp_dst": 53},
                      priority=10, cookie=reactive_cookie(i, True), packet_count=seq + i, byte_count=100 * (seq + i),
                      duration_sec=seq, actions=["output:3"], out_ports=[3]) for i in range(n_flows)]
    sws = [SwitchStats(name=s, dpid=i + 1, packet_in=seq, flow_mod=seq, echo_rtt_ms=0.4,
                       table=TableStat(active_count=n_flows + 1, max_entries=20000),
                       ports=[PortStat(port_no=1, tx_packets=seq * 10)], flows=list(flows) if s == "s1" else [])
           for i, s in enumerate(TOPO.switches)]
    return Snapshot(seq=seq, tick=G0 + seq, timestamp=(G0 + seq) * 0.1, controller=ControllerStats(cpu_percent=1.0),
                    switches=sws, links=[LinkObs("s1", 3, "s2", 3, 1.0)],
                    policy=PolicyState(version=2, digest="d", approved=["x"]))


# ---------------------------------------------------------------- JSON
def test_snapshot_json_round_trip():
    s = mk(5, n_flows=3)
    s.switches[0].misses = [["10.0.0.1", "10.0.9.9", 2]]
    s.switches[0].misses_tail = [10, 12]
    s.switches[0].ports[0].queue_len = 4.0
    text = s.to_json()
    back = Snapshot.from_json(text)
    assert back == s
    assert back.to_json() == text
    d = json.loads(text)
    assert d["format"] == "dtcg-snapshot-1" and d["switches"][0]["flows"][0]["match"]["udp_dst"] == 53
    # unknown keys are ignored (forward compatibility)
    d["switches"][0]["future_field"] = 1
    d["switches"][0]["flows"][0]["extra"] = "x"
    assert Snapshot.from_dict(d).switches[0].flows[0].out_ports == [3]


def test_message_json_round_trip_nan_as_null():
    nv = np.arange(TOPO.n_nodes * N_NODE_FEATURES, dtype=float).reshape(TOPO.n_nodes, N_NODE_FEATURES)
    ev = np.ones((TOPO.n_edges, N_EDGE_FEATURES))
    nv[0, 0] = np.nan
    ev[3, 4] = np.nan
    m = TelemetryMessage(seq=3, tick=7, timestamp=1.5, received_at=1.503, node_values=nv, edge_values=ev,
                         meta={"policy_version": 2})
    d = message_to_dict(m)
    text = json.dumps(d, allow_nan=False)
    assert d["node_values"][0][0] is None and d["edge_values"][3][4] is None
    back = message_from_dict(json.loads(text))
    np.testing.assert_array_equal(np.isnan(back.node_values), np.isnan(nv))
    np.testing.assert_allclose(np.nan_to_num(back.node_values), np.nan_to_num(nv))
    assert (back.seq, back.tick, back.timestamp, back.received_at) == (3, 7, 1.5, 1.503)


def test_signature_canonical():
    a = rule_signature("s1", {"ipv4_dst": "10.0.0.6", "tcp_dst": 22, "eth_type": 2048}, 100, [])
    b = rule_signature("s1", {"eth_type": "2048", "tcp_dst": 22.0, "ipv4_dst": "10.0.0.6"}, 100, [])
    assert a == b
    assert a != rule_signature("s1", {"eth_type": 2048, "ipv4_dst": "10.0.0.6", "tcp_dst": 22}, 100, ["output:1"])
    assert policy_cookie(3, 1) != policy_cookie(4, 1)


# ------------------------------------------------------------ receiver
def test_buffer_reorders_and_drops_duplicates():
    buf = SnapshotBuffer(hold_s=0.05)
    out = []
    for seq, t in ((0, 0.00), (2, 0.20), (1, 0.21), (2, 0.22), (3, 0.30)):
        buf.push(mk(seq), t)
        out += buf.pop_ready(t)
    out += buf.pop_ready(10.0, flush=True)
    assert [r.seq for r in out] == [0, 1, 2, 3]
    assert buf.stats.duplicates == 1


def test_buffer_releases_after_gap_and_flags_late():
    buf = SnapshotBuffer(hold_s=0.05)
    buf.push(mk(0), 0.0)
    assert [r.seq for r in buf.pop_ready(0.0)] == [0]
    buf.push(mk(2), 0.2)                       # seq 1 lost for now
    assert buf.pop_ready(0.21) == []           # waits for the gap
    assert [r.seq for r in buf.pop_ready(0.26)] == [2]
    buf.push(mk(1), 0.3)                       # arrives after 2 was released: delivered, flagged late
    late = buf.pop_ready(0.3)
    assert [r.seq for r in late] == [1] and late[0].late
    assert buf.stats.late == 1


def test_buffer_bounded():
    buf = SnapshotBuffer(capacity=4, hold_s=100.0)
    buf.push(mk(0), 0.0)
    buf.pop_ready(0.0)
    for s in range(2, 10):
        buf.push(mk(s), 0.1)
    assert len(buf) == 4 and buf.stats.dropped_overflow == 4


def test_udp_receiver_in_memory_datagrams_and_chunks():
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("127.0.0.1", 0))
    clock = [0.0]
    rx = UdpReceiver(sock=sock, hold_s=0.05, clock=lambda: clock[0])
    big = mk(1, n_flows=3000)                  # > one datagram: chunked
    dgrams = encode_datagrams(big.to_json(), chunk=20000)
    assert len(dgrams) >= 2
    rx.feed(mk(0).to_json().encode())          # plain JSON datagram
    for d in reversed(dgrams):                 # chunks out of order
        rx.feed(d)
    rx.feed(mk(0).to_json().encode())          # duplicate
    rx.feed(b"garbage")
    clock[0] = 1.0
    got = rx.poll()
    assert [r.seq for r in got] == [0, 1]
    assert len(got[1].snapshot.switches[0].flows) == 3000
    assert rx.stats.duplicates == 1 and rx.stats.bad == 1
    rx.close()


def test_udp_receiver_real_socket_loopback():
    rx = UdpReceiver("127.0.0.1", 0, hold_s=0.0)
    tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        for seq in (1, 0, 2):
            for d in encode_datagrams(mk(seq).to_json()):
                tx.sendto(d, rx.address)
        got = []
        for _ in range(50):
            got += rx.poll(timeout=0.02)
            if len(got) == 3:
                break
        assert sorted(r.seq for r in got) == [0, 1, 2]
        assert all(r.received_at > 0 for r in got)
    finally:
        tx.close()
        rx.close()


def test_reassembler_drops_incomplete():
    ra = Reassembler(max_pending=2)
    parts = [encode_datagrams(mk(s, n_flows=2000).to_json(), s, chunk=5000) for s in range(4)]
    for p in parts:
        ra.feed(p[0])                         # only the first chunk of each
    assert ra.incomplete_dropped == 2


# -------------------------------------------------------------- labels
EVENTS = [
    {"event": "run_start", "t": 100.0},
    {"event": "warmup_end", "t": 130.0},
    {"event": "attack_start", "t": 140.0, "class": "DDoS", "id": 1, "attacker": ["h1"], "victim": "h6", "params": {}},
    {"event": "attack_end", "t": 150.0, "class": "DDoS", "id": 1},
    {"event": "attack_start", "t": 170.0, "class": "PolicyViolation", "id": 2, "attacker": ["h1"], "victim": "h6",
     "params": {}},
    {"event": "attack_end", "t": 175.0, "class": "PolicyViolation", "id": 2},
    {"event": "run_end", "t": 200.0},
]


def test_labels_for_ticks_and_warmup_mask(tmp_path):
    path = tmp_path / "scenario.jsonl"
    log = ScenarioLog(str(path), clock=lambda: 0.0)
    for e in EVENTS:
        e = dict(e)
        log.log(e.pop("event"), t=e.pop("t"), **e)
    loaded = ScenarioLog.load(str(path))
    assert loaded.run_start == 100.0 and loaded.warmup_end == 130.0 and loaded.discarded is None
    tick_end = 100.0 + 0.1 * np.arange(1, 1000)
    lab = labels_for_ticks(tick_end, loaded)
    ddos = (tick_end >= 140.0) & (tick_end < 150.0)
    pv = (tick_end >= 170.0) & (tick_end < 175.0)
    assert (lab[ddos] == CLASSES.index("DDoS")).all() and ddos.sum() == 100
    assert (lab[pv] == CLASSES.index("PolicyViolation")).all()
    assert (lab[~(ddos | pv)] == 0).all()
    # identical to the data pipeline's rule
    np.testing.assert_array_equal(lab, labels_from_scenario(loaded.events, tick_end))
    wm = warmup_mask(tick_end, loaded)
    assert wm.sum() == int((tick_end < 130.0).sum())


def test_scenario_log_api(tmp_path):
    t = [10.0]
    log = ScenarioLog(str(tmp_path / "s.jsonl"), clock=lambda: t[0])
    log.log("run_start", topology="fig3_1", seed=1)
    aid = log.attack_start("ControlPlaneFlood", ["h2"], None, {"rate_pps": 500})
    t[0] = 20.0
    log.attack_end("ControlPlaneFlood", aid)
    log.log("discard", reason="warm-up not completed")
    with pytest.raises(ValueError):
        log.log("attack_start", **{"class": "Normal"})
    with pytest.raises(ValueError):
        log.log("bogus")
    loaded = ScenarioLog.load(str(tmp_path / "s.jsonl"))
    assert loaded.discarded == "warm-up not completed"
    iv = loaded.intervals()
    assert len(iv) == 1 and (iv[0].start, iv[0].end, iv[0].cls) == (10.0, 20.0, "ControlPlaneFlood")
    lines = (tmp_path / "s.jsonl").read_text().splitlines()
    assert json.loads(lines[1])["class"] == "ControlPlaneFlood" and json.loads(lines[1])["id"] == aid


def test_open_attack_lasts_until_run_end():
    log = ScenarioLog.from_events([{"event": "run_start", "t": 0.0},
                                   {"event": "attack_start", "t": 5.0, "class": "DDoS", "id": 1},
                                   {"event": "run_end", "t": 8.0}])
    lab = labels_for_ticks([4.0, 5.0, 7.9, 8.0], log)
    assert lab.tolist() == [0, 1, 1, 0]


# ------------------------------------------------------------- service
def test_service_records_format_read_by_data_pipeline(tmp_path):
    t0 = G0 * 0.1 - 0.1                              # run start on the grid, one step before the first snapshot
    scen = tmp_path / "scenario.jsonl"
    log = ScenarioLog(str(scen))
    log.log("run_start", t=t0)
    log.log("warmup_end", t=t0 + 10.0)
    aid = log.attack_start("DDoS", ["h1"], "h6", {}, t=t0 + 20.0)
    log.attack_end("DDoS", aid, t=t0 + 30.0)
    log.log("run_end", t=t0 + 40.0)
    out = tmp_path / "run.jsonl"
    raw = tmp_path / "raw.jsonl"
    got = []
    svc = CollectorService(TOPO, callback=got.append, telemetry_out=str(out), raw_out=str(raw),
                           scenario_path=str(scen))
    items = [((G0 + k) * 0.1 + 0.004, mk(k)) for k in range(400)]
    items[10], items[11] = items[11], items[10]        # reordered arrival
    for r in iter_ordered(items):
        svc.process(r.snapshot, r.received_at)
    svc.close()
    assert len(got) == 400 and [m.tick for m in got] == list(range(400))
    msgs = read_messages(str(out))                     # the data pipeline's reader
    assert len(msgs) == 400 and msgs[0].node_values.shape == (TOPO.n_nodes, N_NODE_FEATURES)
    assert read_telemetry(str(out))[5].seq == 5
    # tick end = grid time; timestamps within PTP tolerance of the twin's expectation
    for m in msgs[:5]:
        assert abs(m.timestamp - (t0 + (m.tick + 1) * 0.1)) < 1e-6
    ds = build_from_recording(Config(), str(out), str(scen), "fig3_1", None, log=lambda *_: None)
    assert ds.n_ticks == 400 - 99
    assert (ds.labels == CLASSES.index("DDoS")).sum() == 100
    # replay of the raw recording gives the same messages
    out2 = tmp_path / "run2.jsonl"
    svc2 = CollectorService(TOPO, telemetry_out=str(out2), scenario_path=str(scen))
    assert svc2.replay(str(raw)) == 400
    a, b = read_telemetry(str(out)), read_telemetry(str(out2))
    for x, y in zip(a, b):
        np.testing.assert_array_equal(np.isnan(x.node_values), np.isnan(y.node_values))
        np.testing.assert_allclose(np.nan_to_num(x.edge_values), np.nan_to_num(y.edge_values))


def test_service_ignores_snapshots_before_run_start(tmp_path):
    scen = tmp_path / "scenario.jsonl"
    svc = CollectorService(TOPO, scenario_path=str(scen))
    assert svc.process(mk(0), 1.0) is None             # no run_start yet
    ScenarioLog(str(scen)).log("run_start", t=(G0 + 4) * 0.1)
    assert svc.process(mk(3), 1.0) is None             # before run start
    m = svc.process(mk(5), 1.0)
    assert m is not None and m.tick == 0


def test_cli_replay(tmp_path):
    from dt_catgard.collector.receiver import SnapshotWriter
    from dt_catgard.collector.service import main
    raw = tmp_path / "raw.jsonl"
    with SnapshotWriter(str(raw)) as w:
        for k in range(5):
            w.write(mk(k), (G0 + k) * 0.1 + 0.002)
    out = tmp_path / "run.jsonl"
    assert main(["--topology", "fig3_1", "--replay", str(raw), "--out", str(out)]) == 0
    assert len(read_telemetry(str(out))) == 5


def test_cli_replay_gzip_recording(tmp_path):
    """Raw snapshots written as .gz (run_stand.sh) replay like plain JSON lines."""
    import gzip
    from dt_catgard.collector.receiver import SnapshotWriter, read_snapshots
    from dt_catgard.collector.service import main
    raw = tmp_path / "snapshots.jsonl.gz"
    with SnapshotWriter(str(raw)) as w:
        for k in range(5):
            w.write(mk(k), (G0 + k) * 0.1 + 0.002)
    with gzip.open(raw, "rt") as fh:                    # really compressed
        assert len(fh.readlines()) == 5
    assert [s.seq for _, s in read_snapshots(str(raw))] == [mk(k).seq for k in range(5)]
    out = tmp_path / "run.jsonl"
    assert main(["--topology", "fig3_1", "--replay", str(raw), "--out", str(out)]) == 0
    assert len(read_telemetry(str(out))) == 5


def test_compact_flow_rows_equal_named_flows():
    """The Ryu app sends flows as arrays in FlowStat field order; objects by name still parse."""
    from dataclasses import fields as dc_fields
    from dt_catgard.collector.snapshot import FlowStat
    named = dict(table_id=1, priority=10, cookie=7, match={"in_port": 1, "eth_type": 2048, "ipv4_src": "10.0.0.1",
                                                          "ipv4_dst": ["10.0.0.0", "255.255.255.0"]},
                 packet_count=5, byte_count=500, duration_sec=2, duration_nsec=5, idle_timeout=10, hard_timeout=0,
                 actions=["output:2"], out_ports=[2])
    row = [named[f.name] for f in dc_fields(FlowStat)]
    assert row[0] is named["match"]                     # the order the Ryu app writes (match first)
    base = mk(1).to_dict()
    base["switches"][0]["flows"] = [named, row]
    snap = Snapshot.from_dict(json.loads(json.dumps(base)))
    a, b = snap.switches[0].flows
    assert a == b and a.duration == 2.000000005 and a.out_ports == [2]


def test_raw_writer_keeps_received_text(tmp_path):
    from dt_catgard.collector.receiver import SnapshotWriter, read_snapshots
    text = mk(3).to_json()
    raw = tmp_path / "raw.jsonl"
    with SnapshotWriter(str(raw)) as w:
        w.write(mk(3), 123.25, text=text)
    line = json.loads(raw.read_text())
    assert line["received_at"] == 123.25 and line["snapshot"] == json.loads(text)
    (t, snap), = list(read_snapshots(str(raw)))
    assert t == 123.25 and snap.seq == mk(3).seq


def _raw_recording(path, n, sent_after=0.005, recorded_after=0.3):
    """Raw snapshots as the collector records them: sent by the app `sent_after` s after the grid
    point (collected_at), recorded as received `recorded_after` s after it (a busy collector)."""
    from dt_catgard.collector.receiver import SnapshotWriter
    with SnapshotWriter(str(path)) as w:
        for k in range(n):
            s = mk(k)
            s.collected_at = (G0 + k) * 0.1 + sent_after
            w.write(s, (G0 + k) * 0.1 + recorded_after)


def test_replay_reproduces_live_timing(tmp_path):
    scen = tmp_path / "scenario.jsonl"
    ScenarioLog(str(scen)).log("run_start", t=G0 * 0.1 - 0.1)
    raw = tmp_path / "raw.jsonl.gz"
    _raw_recording(raw, 30)
    got = []
    svc = CollectorService(TOPO, callback=got.append, scenario_path=str(scen))
    assert svc.replay(str(raw)) == 30
    for k, m in enumerate(got):
        sent = (G0 + k) * 0.1 + 0.005
        assert m.meta["snapshot_received_at"] == pytest.approx(sent + 0.0005)
        assert sent < m.received_at < sent + 0.05       # ready after parsing + per-tick features, not 0.3 s
    got2 = []
    svc2 = CollectorService(TOPO, callback=got2.append, scenario_path=str(scen))
    assert svc2.replay(str(raw), simulate_timing=False) == 30
    assert [m.received_at for m in got2] == pytest.approx([(G0 + k) * 0.1 + 0.3 for k in range(30)])


def test_replay_queues_behind_slow_flow_tables(tmp_path, monkeypatch):
    """A collector busy longer than the tick with the deferred tables delays the next messages."""
    import time as _time
    from dt_catgard.collector.features import FeatureCollector
    real_finish = FeatureCollector.finish

    def slow_finish(self):
        _time.sleep(0.15)
        return real_finish(self)
    monkeypatch.setattr(FeatureCollector, "finish", slow_finish)
    scen = tmp_path / "scenario.jsonl"
    ScenarioLog(str(scen)).log("run_start", t=G0 * 0.1 - 0.1)
    raw = tmp_path / "raw.jsonl"
    _raw_recording(raw, 6)
    got = []
    svc = CollectorService(TOPO, callback=got.append, scenario_path=str(scen))
    svc.replay(str(raw))
    waits = [m.received_at - m.meta["snapshot_received_at"] for m in got]
    assert all(b > a + 0.03 for a, b in zip(waits, waits[1:]))     # ~0.05 s more each tick


def test_replay_ideal_collector_ignores_backlog(tmp_path, monkeypatch):
    """--replay-ideal-collector: message at the app's send time, even when processing is slow."""
    import time as _time
    from dt_catgard.collector.features import FeatureCollector
    real_finish = FeatureCollector.finish

    def slow_finish(self):
        _time.sleep(0.15)
        return real_finish(self)
    monkeypatch.setattr(FeatureCollector, "finish", slow_finish)
    scen = tmp_path / "scenario.jsonl"
    ScenarioLog(str(scen)).log("run_start", t=G0 * 0.1 - 0.1)
    raw = tmp_path / "raw.jsonl"
    _raw_recording(raw, 6)
    got = []
    svc = CollectorService(TOPO, callback=got.append, scenario_path=str(scen))
    assert svc.replay(str(raw), ideal=True) == 6
    assert [m.received_at for m in got] == pytest.approx([(G0 + k) * 0.1 + 0.005 + 0.0005 for k in range(6)])


def test_replay_ends_warmup_at_its_time(tmp_path):
    t0 = G0 * 0.1 - 0.1
    scen = tmp_path / "scenario.jsonl"
    log = ScenarioLog(str(scen))
    log.log("run_start", t=t0)
    log.log("warmup_end", t=t0 + 0.65)           # between the snapshots requested at t0+0.6 and t0+0.7
    raw = tmp_path / "raw.jsonl"
    _raw_recording(raw, 12)
    seen = []
    svc = CollectorService(TOPO, scenario_path=str(scen))
    svc.callback = lambda m: seen.append((m.tick, svc.features.warmup_over))
    svc.replay(str(raw))
    assert [w for _, w in seen[:6]] == [False] * 6 and all(w for _, w in seen[6:])


def test_service_with_flow_workers_same_messages_and_stops_them(tmp_path, monkeypatch):
    """CollectorService with worker processes for the flow tables (--flow-workers) gives the messages of
    the single-process service, and close() ends the workers; the CLI takes the number from the option or
    DTCG_FLOW_WORKERS (default 4 when listening, 0 for a replay)."""
    import multiprocessing as mp
    from dt_catgard.collector import service as S
    from dt_catgard.collector.receiver import SnapshotWriter
    monkeypatch.delenv("DTCG_FLOW_WORKERS", raising=False)
    t0 = G0 * 0.1 - 0.1
    scen = tmp_path / "scenario.jsonl"
    log = ScenarioLog(str(scen))
    log.log("run_start", t=t0)
    log.log("warmup_end", t=t0 + 2.0)
    outs = []
    for workers in (0, 3):
        got = []
        svc = CollectorService(TOPO, callback=got.append, scenario_path=str(scen), flow_workers=workers)
        for k in range(60):
            svc.process(mk(k, n_flows=3), (G0 + k) * 0.1 + 0.004)
        if workers:
            assert svc.features._pool is not None and len(svc.features._pool.procs) == 3
            procs = list(svc.features._pool.procs)
        svc.close()
        outs.append(got)
    assert svc.features._pool is None and not any(p.is_alive() for p in procs)
    assert not [c for c in mp.active_children() if c.name.startswith("dtcg-flows")]
    assert len(outs[0]) == len(outs[1]) == 60
    for a, b in zip(*outs):
        assert a.node_values.tobytes() == b.node_values.tobytes() and a.edge_values.tobytes() == b.edge_values.tobytes()
    seen = {}
    real = S.CollectorService

    class Probe(real):
        def __init__(self, *a, **k):
            seen["workers"] = k.get("flow_workers")
            super().__init__(*a, **k)
    raw = tmp_path / "raw.jsonl"
    with SnapshotWriter(str(raw)) as w:
        for k in range(3):
            w.write(mk(k), (G0 + k) * 0.1 + 0.004)
    S.CollectorService = Probe
    try:
        S.main(["--replay", str(raw), "--out", str(tmp_path / "a.jsonl")])
        assert seen["workers"] == 0
        S.main(["--replay", str(raw), "--out", str(tmp_path / "b.jsonl"), "--flow-workers", "2"])
        assert seen["workers"] == 2
    finally:
        S.CollectorService = real
