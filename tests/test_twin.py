import math

import numpy as np

from dt_catgard.config import TwinCfg
from dt_catgard.schema import NODE_INDEX, N_EDGE_FEATURES, N_NODE_FEATURES
from dt_catgard.telemetry import TelemetryMessage
from dt_catgard.topology import Topology
from dt_catgard.twin import DigitalTwin, run_twin

TOPO = Topology.fig3_1()
CPU = NODE_INDEX["cpu_util"]
ENT = NODE_INDEX["src_entropy"]


def msg(tick, value=1.0, seq=None, skew_ms=0.0, delay_ms=2.0):
    nv = np.full((TOPO.n_nodes, N_NODE_FEATURES), value, dtype=np.float32)
    ev = np.full((TOPO.n_edges, N_EDGE_FEATURES), value, dtype=np.float32)
    ts = (tick + 1) * 0.1 + skew_ms / 1000
    return TelemetryMessage(seq=tick if seq is None else seq, tick=tick, timestamp=ts,
                            received_at=(tick + 1) * 0.1 + delay_ms / 1000, node_values=nv, edge_values=ev)


def test_smoothing_2_2_applies_to_twin_state_only():
    cfg = TwinCfg(alpha=0.5)
    tw = DigitalTwin(TOPO, cfg)
    tw.step(0, [msg(0, 10.0)])
    rec = tw.step(1, [msg(1, 20.0)])
    c0 = TOPO.index["c0"]
    h1 = TOPO.index["h1"]
    assert math.isclose(rec.node_x[c0, CPU], 0.5 * 20 + 0.5 * 10)   # Z: α·y + (1 − α)·S
    assert math.isclose(rec.node_x[h1, ENT], 20.0)                  # X: as measured
    assert rec.node_mask[h1, ENT] and not rec.node_mask[h1, CPU]    # not applicable -> 0 with mask 0
    assert rec.node_x[h1, CPU] == 0.0


def test_quarantine_on_ptp_skew():
    tw = DigitalTwin(TOPO, TwinCfg())
    tw.step(0, [msg(0, 1.0)])
    rec = tw.step(1, [msg(1, 5.0, skew_ms=2.0)])
    assert rec.quarantined and not rec.accepted
    assert rec.node_x[TOPO.index["h1"], ENT] == 1.0    # last value kept


def test_forward_fill_two_ticks_then_mask():
    tw = DigitalTwin(TOPO, TwinCfg())
    tw.step(0, [msg(0, 3.0)])
    h1 = TOPO.index["h1"]
    r1, r2, r3 = tw.step(1, []), tw.step(2, []), tw.step(3, [])
    assert r1.node_mask[h1, ENT] and r2.node_mask[h1, ENT]
    assert not r3.node_mask[h1, ENT] and r3.node_x[h1, ENT] == 0.0


def test_sequence_and_schema_checks():
    tw = DigitalTwin(TOPO, TwinCfg())
    tw.step(0, [msg(0)])
    rec = tw.step(1, [msg(1, seq=0)])           # repeated sequence number
    assert not rec.accepted and tw.stats.rejected_sequence == 1
    bad = msg(2)
    bad.node_values = bad.node_values[:, :5]    # wrong schema
    rec = tw.step(2, [bad])
    assert not rec.accepted and tw.stats.rejected_schema == 1


def test_freshness_2_3():
    cfg = TwinCfg(kappa_s=0.5)
    tw = DigitalTwin(TOPO, cfg)
    assert tw.step(0, [msg(0)]).freshness == 1.0
    for t in (1, 2):
        tw.step(t, [])
    rec = tw.step(3, [])
    assert math.isclose(rec.freshness, math.exp(-0.3 / 0.5), rel_tol=1e-6)
    assert rec.freshness < cfg.freshness_min    # 300 ms lag blocks automation (table 3.7)


def test_run_twin_late_messages_are_stale_not_lost():
    msgs = [msg(t, float(t), delay_ms=320.0) for t in range(10)]   # every message 3+ ticks late
    recs = run_twin(TOPO, TwinCfg(), msgs, 10)
    assert recs[1].freshness == 0.0 or recs[1].freshness < 1
    later = recs[9]
    assert later.status == "stale"
    assert later.freshness < 0.6


def test_initialised_flag():
    tw = DigitalTwin(TOPO, TwinCfg())
    assert not tw.initialised
    tw.step(0, [msg(0)])
    assert tw.initialised
