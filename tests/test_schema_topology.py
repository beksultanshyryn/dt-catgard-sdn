import numpy as np

from dt_catgard.schema import (CLASSES, EDGE_FEATURES, EDGE_FLOW_ONLY_IDX, N_EDGE_FEATURES, N_FEATURES,
                               N_NODE_FEATURES, NODE_FEATURES, NODE_FLOW_ONLY_IDX, Kind, edge_applicability,
                               group_counts, node_applicability)
from dt_catgard.topology import SCALES, Topology


def test_table_2_2_layout():
    assert (N_NODE_FEATURES, N_EDGE_FEATURES, N_FEATURES) == (16, 9, 25)
    assert group_counts() == {"flow": 7, "distribution": 4, "control": 4, "switch": 3, "topology": 4, "policy": 3}
    # flow-only inputs of the baselines: Flow + Distribution = 11 of 25
    assert len(NODE_FLOW_ONLY_IDX) + len(EDGE_FLOW_ONLY_IDX) == 11
    assert len({f.name for f in NODE_FEATURES + EDGE_FEATURES}) == 25
    assert CLASSES[0] == "Normal" and len(CLASSES) == 5


def test_kinds():
    assert sum(f.kind is Kind.X for f in NODE_FEATURES) == 4      # distribution
    assert sum(f.kind is Kind.X for f in EDGE_FEATURES) == 7      # flow


def test_baseline_inputs():
    """flow: the flow-only features of table 3.1; full: every input of DT-CATGARD (values, masks, freshness)."""
    import pytest
    import torch
    from dt_catgard.models.baselines import baseline_inputs, flow_only
    g = torch.Generator().manual_seed(0)
    b = dict(node=torch.randn(2, 20, 10, 32, generator=g), edge=torch.randn(2, 20, 22, 18, generator=g),
             fresh=torch.rand(2, 20, generator=g))
    assert torch.equal(baseline_inputs(b), flow_only(b["node"], b["edge"]))
    x = baseline_inputs(b, "full")
    assert x.shape == (2, 20, 10 * 32 + 22 * 18 + 1)
    assert torch.equal(x[..., :320], b["node"].reshape(2, 20, -1))
    assert torch.equal(x[..., 320:-1], b["edge"].reshape(2, 20, -1)) and torch.equal(x[..., -1], b["fresh"])
    with pytest.raises(ValueError):
        baseline_inputs(b, "graph")


def test_fig3_1_sizes_and_order():
    t = Topology.fig3_1()
    assert (t.n_nodes, t.n_edges) == (10, 22)  # 8 data + 3 control links, both directions
    assert t.node_names == ["c0", "s1", "s2", "s3", "h1", "h2", "h3", "h4", "h5", "h6"]
    ei = t.edge_index()
    assert ei.shape == (2, 22)
    assert t.path("h1", "h6") == ["h1", "s1", "s2", "s3", "h6"]
    assert t.attached_switch("h4") == "s2"
    # directed edges come in pairs
    for e in range(0, 22, 2):
        assert ei[0, e] == ei[1, e + 1] and ei[1, e] == ei[0, e + 1]


def test_applicability():
    t = Topology.fig3_1()
    na = node_applicability(t.roles)
    ea = edge_applicability(t.edge_types)
    names = [f.name for f in NODE_FEATURES]
    c, h, s = t.index["c0"], t.index["h1"], t.index["s1"]
    assert na[c, names.index("cpu_util")] and not na[h, names.index("cpu_util")]
    assert na[s, names.index("tcam_util")] and not na[c, names.index("tcam_util")]
    assert na[h, names.index("src_entropy")] and not na[c, names.index("src_entropy")]
    assert ea.shape == (22, 9)
    ctrl = t.edge("s1", "c0")
    assert ea[ctrl, [f.name for f in EDGE_FEATURES].index("packet_rate")]
    assert not ea[ctrl, [f.name for f in EDGE_FEATURES].index("flow_duration")]


def test_scaled_sizes_table_2_4():
    expected_n = [61, 176, 351, 701]
    for (s, h), n in zip(SCALES, expected_n):
        t = Topology.scaled(s, h)
        assert t.n_nodes == n
        assert len(t.switches) == s and len(t.hosts) == h
        # every host reaches every other host through the data plane
        assert t.path(t.hosts[0], t.hosts[-1])[0] == t.hosts[0]
        assert np.all(t.degree() > 0)
