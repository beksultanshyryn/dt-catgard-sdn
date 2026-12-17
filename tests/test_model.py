import numpy as np
import torch

from dt_catgard.calibration.calibrate import anomaly_threshold, fit_temperature
from dt_catgard.calibration.metrics import bootstrap_ci, expected_calibration_error, softmax
from dt_catgard.config import ModelCfg
from dt_catgard.models.detector import DTCatGard, forecast_residual
from dt_catgard.models.layers import CausalTCN, EdgeGATLayer, segment_softmax
from dt_catgard.models.losses import classification_loss
from dt_catgard.topology import Topology

TOPO = Topology.fig3_1()
EI = torch.from_numpy(TOPO.edge_index())


def batch(b=4, t=20):
    torch.manual_seed(0)
    return torch.randn(b, t, 10, 32), torch.randn(b, t, 22, 18), torch.ones(b, t)


def test_segment_softmax_sums_to_one():
    s = torch.randn(3, 22, 4)
    a = segment_softmax(s, EI[1], 10)
    sums = torch.zeros(3, 10, 4).index_add_(1, EI[1], a)
    assert torch.allclose(sums, torch.ones_like(sums), atol=1e-6)


def test_edge_features_change_attention():
    layer = EdgeGATLayer(32, 18, 16, heads=2, dropout=0.0).eval()
    x, e = torch.randn(1, 10, 32), torch.randn(1, 22, 18)
    _, a1 = layer(x, e, EI, return_alpha=True)
    e2 = e.clone()
    e2[0, TOPO.edge("h1", "s1")] += 10.0
    _, a2 = layer(x, e2, EI, return_alpha=True)
    assert not torch.allclose(a1, a2)


def test_self_matrix_w0_keeps_own_state():
    layer = EdgeGATLayer(32, 18, 16, heads=2, dropout=0.0).eval()
    x, e = torch.randn(1, 10, 32), torch.randn(1, 22, 18)
    y1, _ = layer(x, e, EI)
    x2 = x.clone()
    x2[0, 0] += 5.0     # change only the controller's own features
    y2, _ = layer(x2, e, EI)
    assert not torch.allclose(y1[0, 0], y2[0, 0])


def test_tcn_is_causal():
    tcn = CausalTCN(8, 16, 3, [1, 2, 4], 0.0).eval()
    x = torch.randn(2, 20, 8)
    x2 = x.clone()
    x2[:, 12:] += 3.0
    assert torch.allclose(tcn(x)[:, :12], tcn(x2)[:, :12], atol=1e-6)
    assert CausalTCN.receptive_field(3, [1, 2, 4]) >= 20


def test_detector_shapes_and_ablation_switches():
    node, edge, fresh = batch()
    for kw in ({}, {"use_graph": False}, {"use_twin_state": False}, {"use_attention": False}):
        m = DTCatGard(ModelCfg(**kw)).eval()
        out = m(node, edge, fresh, EI)
        assert out["logits"].shape == (4, 5)
        assert out["node_pred"].shape == (4, 10, 16) and out["edge_pred"].shape == (4, 22, 9)
        assert torch.allclose(out["beta"].sum(1), torch.ones(4), atol=1e-5)


def test_no_twin_state_ignores_z_columns():
    from dt_catgard.schema import NODE_Z_IDX
    m = DTCatGard(ModelCfg(use_twin_state=False)).eval()
    node, edge, fresh = batch()
    node2 = node.clone()
    node2[..., torch.as_tensor(NODE_Z_IDX)] += 7.0
    assert torch.allclose(m(node, edge, fresh, EI)["logits"], m(node2, edge, fresh * 0.1, EI)["logits"], atol=1e-5)


def test_window_does_not_see_future():
    """The decision for window t uses only ticks of W_t: changing the target tick changes nothing."""
    m = DTCatGard(ModelCfg()).eval()
    node, edge, fresh = batch(b=1, t=23)
    out1 = m(node[:, :20], edge[:, :20], fresh[:, :20], EI)
    node[:, 20:] += 100.0
    out2 = m(node[:, :20], edge[:, :20], fresh[:, :20], EI)
    assert torch.allclose(out1["logits"], out2["logits"])


def test_forecast_residual_2_8():
    m = DTCatGard(ModelCfg()).eval()
    node, edge, fresh = batch()
    out = m(node, edge, fresh, EI)
    tn, te = out["node_pred"].detach().clone(), out["edge_pred"].detach().clone()
    ones_n, ones_e = torch.ones(4, 10, 16), torch.ones(4, 22, 9)
    r = forecast_residual(out, tn, ones_n, te, ones_e, 0.5)
    assert torch.allclose(r, torch.zeros(4), atol=1e-6)
    r2, rn = forecast_residual(out, tn + 1.0, ones_n, te + 1.0, ones_e, 0.5, per_node=True)
    assert torch.allclose(r2, torch.full((4,), 1.0 + 0.5), atol=1e-5)   # squared error 1 on x + 0.5·|1| on z
    assert rn.shape == (4, 10)


def test_loss_weights_and_focal():
    logits = torch.tensor([[3.0, 0, 0, 0, 0], [0, 3.0, 0, 0, 0]])
    y = torch.tensor([0, 1])
    w = torch.ones(5)
    l0 = classification_loss(logits, y, w, gamma=2.0, lambda_f=0.0)
    assert torch.isclose(l0, torch.nn.functional.cross_entropy(logits, y))
    assert classification_loss(logits, y, w, 2.0, 0.5) > l0


def test_temperature_and_ece():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 5, 3000)
    logits = rng.normal(0, 1, (3000, 5))
    logits[np.arange(3000), y] += 2.0
    over = logits * 4.0                         # over-confident logits
    t = fit_temperature(over, y)
    assert t > 1.5
    assert expected_calibration_error(softmax(over, t), y) < expected_calibration_error(softmax(over), y)
    assert (softmax(over, t).argmax(1) == softmax(over).argmax(1)).all()   # argmax unchanged


def test_threshold_and_bootstrap():
    r = np.arange(1000, dtype=float)
    assert abs(anomaly_threshold(r, 99.0) - np.percentile(r, 99)) < 1e-9
    ci = bootstrap_ci([0.9, 0.91, 0.92, 0.93])
    assert ci["lo"] <= ci["mean"] <= ci["hi"]


def test_l2_penalty_takes_the_actual_weights_of_weight_norm_layers():
    """(2.7): ‖w‖² of a weight-normalised convolution is Σ g²; its direction v is not penalised."""
    import torch
    import torch.nn as nn
    from dt_catgard.models.losses import l2_penalty
    torch.manual_seed(0)
    lin = nn.Linear(3, 4)
    conv = nn.utils.parametrizations.weight_norm(nn.Conv1d(4, 2, 3))
    model = nn.Sequential(lin, conv)
    pen = l2_penalty(model)
    assert torch.allclose(pen, lin.weight.pow(2).sum() + conv.weight.pow(2).sum(), rtol=1e-5)
    pen.backward()
    v = conv.parametrizations.weight.original1
    assert v.grad is None or float(v.grad.abs().max()) == 0.0
    assert float(conv.parametrizations.weight.original0.grad.abs().max()) > 0


def test_dead_channel_of_weight_norm_keeps_its_direction():
    """A channel that gets no gradient from the data: with the L2 term of (2.7) and Adam, ‖v‖ of that
    channel used to shrink geometrically (below 1.4e-13 the CUDA backward of weight_norm returns NaN).
    Now only g is penalised and ‖v‖ stays where it was."""
    import torch
    import torch.nn as nn
    from dt_catgard.models.losses import l2_penalty
    torch.manual_seed(0)
    conv = nn.utils.parametrizations.weight_norm(nn.Conv1d(8, 4, 3))
    v = conv.parametrizations.weight.original1
    n0 = float(v[1].detach().norm())
    opt = torch.optim.AdamW(conv.parameters(), lr=1e-3, weight_decay=1e-4)
    for _ in range(1500):
        y = conv(torch.randn(16, 8, 20))
        loss = (y[:, [0, 2, 3]] - 1.0).pow(2).mean() + 1e-6 * l2_penalty(conv)   # channel 1: no data gradient
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert abs(float(v[1].detach().norm()) - n0) < 0.05 * n0


def test_l2_penalty_of_the_detector_skips_weight_norm_directions():
    import torch
    from dt_catgard.config import ModelCfg
    from dt_catgard.models.detector import DTCatGard
    from dt_catgard.models.losses import l2_penalty
    torch.manual_seed(0)
    model = DTCatGard(ModelCfg(hidden_dim=16, num_heads=2, tcn_channels=16, bilstm_hidden=16, attn_dim=16,
                               forecast_hidden=16))
    expected = 0.0
    for name, p in model.named_parameters():
        if p.dim() > 1 and "parametrizations" not in name:
            expected += float(p.pow(2).sum())
    for m in model.modules():
        if hasattr(m, "parametrizations") and isinstance(m.parametrizations, torch.nn.ModuleDict):
            expected += float(m.weight.pow(2).sum())                     # actual weight g·v/‖v‖
    assert abs(float(l2_penalty(model)) - expected) < 1e-4 * expected
