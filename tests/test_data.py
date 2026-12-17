import numpy as np
import pytest

from dt_catgard.config import Config, GeneratorCfg
from dt_catgard.data.store import TickDataset
from dt_catgard.data.synthetic import CLS, SyntheticSDN, entropy_bits
from dt_catgard.data.windows import Scaler, WindowData, class_weights, iterate_batches, smote_plan, time_split
from dt_catgard.schema import NODE_INDEX
from dt_catgard.topology import Topology
from dt_catgard.twin import run_twin


def test_entropy_examples():
    # 96 % / 4 % of packets from two addresses -> about 0.24 bit; uniform over K -> log2 K
    h = entropy_bits(np.array([[96.0, 4.0]]), np.array([0.0]))
    assert abs(h[0] - 0.2423) < 1e-3
    assert abs(entropy_bits(np.array([[5.0] * 8]), np.array([0.0]))[0] - 3.0) < 1e-9
    # 77 distinct spoofed sources, one packet each
    assert abs(entropy_bits(np.zeros((1, 3)), np.array([77.0]))[0] - np.log2(77)) < 1e-9
    assert entropy_bits(np.zeros((1, 3)), np.array([0.0]))[0] == 0.0


@pytest.fixture(scope="module")
def small_ds():
    cfg = Config()
    g = GeneratorCfg(n_runs=2, ticks_per_run=1600, attack_duration_s=[8, 15], normal_gap_s=[8, 15])
    topo = Topology.fig3_1()
    sim = SyntheticSDN(topo, g)
    parts = []
    for r in range(2):
        run = sim.run(r, 100 + r)
        recs = run_twin(topo, cfg.twin, run.messages, run.n_ticks)
        parts.append(TickDataset.from_records(recs, run.labels, r, topo.edge_index(), start=run.warmup_ticks))
    return TickDataset.concat(parts)


def test_generator_deterministic():
    g = GeneratorCfg(n_runs=1, ticks_per_run=600)
    sim = SyntheticSDN(Topology.fig3_1(), g)
    a, b = sim.run(0, 7), sim.run(0, 7)
    assert len(a.messages) == len(b.messages)
    assert np.allclose(np.nan_to_num(a.messages[-1].node_values), np.nan_to_num(b.messages[-1].node_values))


def test_attack_mechanics_visible(small_ds):
    ds = small_ds
    c0 = 0
    pin = ds.node_x[:, c0, NODE_INDEX["packet_in_rate"]]
    lab = ds.labels
    if (lab == CLS["ControlPlaneFlood"]).any():
        assert np.median(pin[lab == CLS["ControlPlaneFlood"]]) > 2 * np.median(pin[lab == 0])
    assert set(np.unique(lab)) <= set(range(5))


def test_split_is_temporal_and_purged(small_ds):
    sp = time_split(small_ds, 20, 3)
    assert sp.train.max() < sp.val.min() < sp.val.max() < sp.test.min()
    # no window or target crosses a part boundary or a run boundary
    for part in ("train", "val", "test"):
        ends = getattr(sp, part)
        lo, hi = ends - 19, ends + 3
        assert np.all(small_ds.run_id[lo] == small_ds.run_id[hi])
    assert len(np.intersect1d(sp.part_ticks("train"), sp.part_ticks("test"))) == 0
    assert len(np.intersect1d(sp.part_ticks("train"), sp.part_ticks("val"))) == 0


def test_scaler_fitted_on_train_only(small_ds):
    sp = time_split(small_ds, 20, 3)
    sc = Scaler.fit(small_ds, sp.part_ticks("train"))
    zn, ze = sc.transform(small_ds)
    tr = sp.part_ticks("train")
    m = small_ds.node_mask[tr]
    vals = zn[tr][m]
    assert abs(vals.mean()) < 0.2
    assert np.all(zn[~small_ds.node_mask] == 0)


def test_window_shapes_smote_and_weights(small_ds):
    sp = time_split(small_ds, 20, 3)
    sc = Scaler.fit(small_ds, sp.part_ticks("train"))
    wd = WindowData(small_ds, sc, 20, 3)
    b = next(iterate_batches(wd, sp.train, 8))
    assert b["node"].shape == (8, 20, 10, 32) and b["edge"].shape == (8, 20, 22, 18)
    assert b["fresh"].shape == (8, 20) and b["tgt_node"].shape == (8, 10, 16)
    plan = smote_plan(wd, sp.train, ratio=0.5, k=3, seed=0)
    if len(plan):
        y = wd.labels[sp.train].numpy()
        assert np.all(y[np.searchsorted(sp.train, plan.i1)] == plan.y)   # same class neighbours
        assert np.all(y[np.searchsorted(sp.train, plan.i2)] == plan.y)
        sb = wd.gather_smote(*(__import__("torch").as_tensor(a) for a in (plan.i1[:4], plan.i2[:4], plan.lam[:4], plan.y[:4])))
        assert float(sb["fc_weight"].sum()) == 0.0    # SMOTE windows never train the forecast head
    w = class_weights(np.array([0] * 60 + [1] * 10 + [2] * 10 + [3] * 10 + [4] * 10))
    assert abs(w.mean() - 1) < 1e-6 and w[1] > w[0]


def _has_cuda() -> bool:
    import torch
    return torch.cuda.is_available()


def test_window_data_to_cpu_is_itself(small_ds):
    sp = time_split(small_ds, 20, 3)
    wd = WindowData(small_ds, Scaler.fit(small_ds, sp.part_ticks("train")), 20, 3)
    assert wd.device.type == "cpu" and wd.to("cpu") is wd and wd.cpu() is wd


@pytest.mark.skipif(not _has_cuda(), reason="no CUDA device")
def test_batches_built_on_the_gpu_are_the_same_bit_for_bit(small_ds):
    """WindowData.to("cuda"): the SMOTE plan and every batch (training: shuffled, with SMOTE windows;
    evaluation: in order) are the same bit for bit as the batches built on the CPU."""
    import torch
    sp = time_split(small_ds, 20, 3)
    wd = WindowData(small_ds, Scaler.fit(small_ds, sp.part_ticks("train")), 20, 3)
    gd = wd.to("cuda")
    assert gd.device.type == "cuda" and gd.to("cuda") is gd and gd.cpu() is wd and gd.to("cpu") is wd
    assert gd.labels.device.type == "cpu" and gd.clean_normal.device.type == "cpu"   # for numpy callers
    plan = smote_plan(wd, sp.train, ratio=0.5, k=3, seed=0)
    assert len(plan)
    plan_g = smote_plan(gd, sp.train, ratio=0.5, k=3, seed=0)
    for k in ("i1", "i2", "lam", "y"):
        assert np.array_equal(getattr(plan, k), getattr(plan_g, k)), k

    def bits(t):
        return t.view(torch.int32) if t.dtype == torch.float32 else t

    n = 0
    for ends, kw in ((sp.train, dict(shuffle=True, seed=7, smote=plan)), (sp.val, {})):
        for b, g in zip(iterate_batches(wd, ends, 64, **kw), iterate_batches(gd, ends, 64, **kw), strict=True):
            assert b.keys() == g.keys()
            for k in b:
                assert g[k].device.type == "cuda" and g[k].dtype == b[k].dtype, k
                assert torch.equal(bits(b[k]), bits(g[k].cpu())), k
            n += 1
    assert n > 2


def test_nonfinite_present_cells_are_masked(small_ds):
    """A value that is NaN or ±inf although its mask says present must not reach the model."""
    import copy
    import torch
    ds = copy.deepcopy(small_ds)
    present = np.argwhere(ds.node_mask)
    (t1, n1, f1), (t2, n2, f2) = present[0], present[len(present) // 2]
    ds.node_x[t1, n1, f1] = np.inf
    ds.node_x[t2, n2, f2] = np.nan
    pe = np.argwhere(ds.edge_mask)[0]
    ds.edge_x[tuple(pe)] = -np.inf
    sp = time_split(ds, 20, 3)
    sc = Scaler.fit(ds, sp.part_ticks("train"))
    assert np.isfinite(sc.node_mu).all() and np.isfinite(sc.node_sd).all() and np.isfinite(sc.edge_mu).all()
    wd = WindowData(ds, sc, 20, 3)
    assert wd.n_nonfinite == 3
    for t in (wd.node, wd.edge, wd.node_z, wd.edge_z, wd.fresh):
        assert torch.isfinite(t).all()
    nf = wd.node_z.shape[-1]
    assert wd.node[t1, n1, nf + f1] == 0 and wd.node_m[t2, n2, f2] == 0     # mask channel and target mask


def test_guarded_step_skips_nonfinite_loss():
    import torch
    from dt_catgard.training.trainer import guarded_step
    torch.manual_seed(0)
    model = torch.nn.Linear(4, 2)
    opt = torch.optim.AdamW(model.parameters(), lr=0.1)
    w0 = model.weight.detach().clone()
    x = torch.randn(8, 4)
    assert not guarded_step(model, opt, model(x).sum() * float("nan"), 1.0)     # NaN loss: no step
    assert not guarded_step(model, opt, (model(x) * float("inf")).sum(), 1.0)   # inf loss: no step
    assert torch.equal(model.weight, w0)
    assert guarded_step(model, opt, model(x).pow(2).sum(), 1.0)                # finite: step
    assert not torch.equal(model.weight, w0) and torch.isfinite(model.weight).all()


def test_run_split_leave_one_run_out(small_ds):
    from dt_catgard.data.windows import run_split
    runs = list(dict.fromkeys(small_ds.run_id.tolist()))
    for k, rid in enumerate(runs):
        sp = run_split(small_ds, 20, 3, k, val_fraction=0.125)
        assert len(sp.train) and len(sp.val) and len(sp.test)
        assert (small_ds.run_id[sp.test] == rid).all()                       # test = run k only
        assert not (small_ds.run_id[np.concatenate([sp.train, sp.val])] == rid).any()
        for a, b in (("train", "val"), ("train", "test"), ("val", "test")):   # purge: no shared tick
            assert len(np.intersect1d(sp.part_ticks(a), sp.part_ticks(b))) == 0
        rest = int((small_ds.run_id != rid).sum())
        assert abs(len(sp.val) - 0.125 * rest) < 0.125 * rest * 0.5           # about the last 12.5 % of the others
        for part in ("train", "val", "test"):                                 # windows inside one run
            ends = getattr(sp, part)
            assert (small_ds.run_id[ends - 19] == small_ds.run_id[ends + 3]).all()
    with pytest.raises(ValueError):
        run_split(small_ds, 20, 3, len(runs))


def test_run_split_holdout_of_several_runs(small_ds):
    """Several test runs at once (hold-out of later recordings): the test part is exactly those runs,
    training and validation come from the others, no tick is shared by two parts."""
    from dt_catgard.data.windows import run_split
    ds = TickDataset.concat([small_ds, _shift_runs(small_ds, 2)])        # 4 runs: 0, 1, 2, 3
    runs = list(dict.fromkeys(ds.run_id.tolist()))
    sp = run_split(ds, 20, 3, [2, 3], val_fraction=0.125)
    assert set(ds.run_id[sp.test].tolist()) == {runs[2], runs[3]}
    assert not np.isin(ds.run_id[np.concatenate([sp.train, sp.val])], [runs[2], runs[3]]).any()
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        assert len(np.intersect1d(sp.part_ticks(a), sp.part_ticks(b))) == 0
    with pytest.raises(ValueError):
        run_split(ds, 20, 3, [0, 1, 2, 3])                                   # nothing left to train on
    assert np.array_equal(run_split(ds, 20, 3, 1).test, run_split(ds, 20, 3, [1]).test)


def _shift_runs(ds, by):
    import copy
    out = copy.deepcopy(ds)
    out.run_id = out.run_id + by
    return out


def test_runs_from_uses_natural_order_of_run_names():
    from dt_catgard.data.windows import runs_from
    ds = TickDataset.concat([_tiny_part(i) for i in range(4)])
    ds.meta["run_dirs"] = ["runs/stand/s2/r01", "runs/stand/s2/r02", "runs/stand/s2/r09", "runs/stand/s2/r10"]
    assert runs_from(ds, "r02") == [1, 2, 3]
    assert runs_from(ds, "r9") == [2, 3]                  # r10 after r9 (natural order, not text order)
    assert runs_from(ds, "r11") == []
    ds.meta["run_dirs"] = []
    with pytest.raises(ValueError):
        runs_from(ds, "r02")


def _tiny_part(run):
    n, topo = 30, Topology.fig3_1()
    return TickDataset(node_x=np.zeros((n, topo.n_nodes, 16), np.float32), node_mask=np.ones((n, topo.n_nodes, 16), bool),
                       edge_x=np.zeros((n, topo.n_edges, 9), np.float32), edge_mask=np.ones((n, topo.n_edges, 9), bool),
                       freshness=np.ones(n, np.float32), labels=np.zeros(n, np.int64), run_id=np.full(n, run),
                       tick=np.arange(n), edge_index=topo.edge_index(), meta={})


def test_exclude_classes_removes_every_window_that_touches_the_class(small_ds):
    """Leave-one-attack-class-out: no training or validation window has a tick of the left-out class in
    its input or forecast target; the test part is unchanged; other classes keep their windows."""
    from dt_catgard.data.windows import class_indices, exclude_classes, time_split
    from dt_catgard.schema import CLASSES
    sp = time_split(small_ds, 20, 3)
    k = CLASSES.index("ControlPlaneFlood")
    assert class_indices("ControlPlaneFlood") == [k] == class_indices([" ControlPlaneFlood "])
    assert class_indices("DDoS,PolicyViolation") == [1, 4] and class_indices(None) == [] == class_indices("")
    with pytest.raises(ValueError):
        class_indices("Normal")
    with pytest.raises(ValueError):
        class_indices("Botnet")
    out, dropped = exclude_classes(sp, small_ds, [k])
    assert np.array_equal(out.test, sp.test)
    for part in ("train", "val"):
        ends = getattr(out, part)
        span = ends[:, None] + np.arange(-19, 4)[None, :]
        assert not (small_ds.labels[span] == k).any()
        assert dropped[part] == len(getattr(sp, part)) - len(ends)
        # a window is only dropped if it touches the class
        gone = np.setdiff1d(getattr(sp, part), ends)
        assert (small_ds.labels[gone[:, None] + np.arange(-19, 4)[None, :]] == k).any(axis=1).all()
    assert dropped["train"] > 0
    assert (small_ds.labels[out.train] == CLASSES.index("DDoS")).any()        # the others are still there


def test_prepare_leaves_a_class_out_of_training(tmp_path):
    """data.split.exclude_classes through prepare(): split.json records it and has no window of the class
    in training or validation; a model trains and is tested on the full test part."""
    import json
    from dt_catgard.config import load_config
    from dt_catgard.schema import CLASSES
    from dt_catgard.training.runner import prepare, run_seed
    cfg = load_config("configs/demo.yaml", {
        "paths.data_dir": str(tmp_path / "data"), "paths.runs_dir": str(tmp_path / "runs"),
        "paths.results_dir": str(tmp_path / "res"), "data.dataset": "tiny_loaco", "data.generator.n_runs": 2,
        "data.generator.ticks_per_run": 1500, "data.generator.attack_duration_s": [6, 10],
        "data.generator.normal_gap_s": [6, 10], "model.hidden_dim": 16, "model.num_heads": 2,
        "model.tcn_channels": 16, "model.bilstm_hidden": 16, "model.attn_dim": 16, "model.forecast_hidden": 16,
        "train.epochs": 1, "train.batch_size": 64, "ensemble.size": 1,
        "data.split.exclude_classes": "FlowTableSaturation"})
    prep = prepare(cfg, log=lambda *_: None)
    k = CLASSES.index("FlowTableSaturation")
    sp = json.loads((prep.root / "common" / "split.json").read_text())
    assert sp["exclude_classes"] == ["FlowTableSaturation"] and sp["excluded_windows_dropped"]["train"] > 0
    assert sp["class_counts"]["train"][k] == 0 and sp["class_counts"]["val"][k] == 0
    assert sp["class_counts"]["test"][k] > 0
    m = run_seed(prep, 0, log=lambda *_: None)
    import pandas as pd
    df = pd.read_csv(prep.root / "dtcatgard" / "seed_00" / "predictions.csv")
    assert (df["y_true"] == k).any() and "anomaly" in df
    # every window of the left-out class in the data set is evaluated too (none was trained on)
    held = pd.read_csv(prep.root / "dtcatgard" / "seed_00" / "heldout_predictions.csv")
    assert len(held) == len(prep.heldout) > (df["y_true"] == k).sum() and (held["y_true"] == k).all()
    assert not np.isin(held["id"], np.concatenate([prep.split.train, prep.split.val])).any()
    h = m["heldout_all"]["FlowTableSaturation"]
    assert h["n"] == len(held) and h["episodes"] >= 2
    assert 0.0 <= h["detected"]["lo"] <= h["detected"]["rate"] <= h["detected"]["hi"] <= 1.0


def test_heldout_ends_and_episodes(small_ds):
    from dt_catgard.calibration.metrics import cluster_bootstrap_rate
    from dt_catgard.data.windows import episode_segments, heldout_ends, valid_ends
    from dt_catgard.schema import CLASSES
    k = CLASSES.index("DDoS")
    ends = valid_ends(small_ds, 20, 3)
    run = small_ds.run_id
    assert ((run[ends - 19] == run[ends]) & (run[ends + 3] == run[ends])).all()
    held = heldout_ends(small_ds, 20, 3, classes=[k])
    assert len(held) and (small_ds.labels[held] == k).all()
    assert set(held) == set(ends[small_ds.labels[ends] == k])
    seg = episode_segments(held, run)
    # a new segment exactly where the ends jump or the run changes
    jumps = np.flatnonzero((np.diff(held) != 1) | (run[held[1:]] != run[held[:-1]])) + 1
    assert seg[0] == 0 and np.array_equal(np.flatnonzero(np.diff(seg)) + 1, jumps)
    r = cluster_bootstrap_rate([4, 0, 2], [4, 4, 4], n_boot=500)
    assert abs(r["rate"] - 0.5) < 1e-12 and r["lo"] < 0.5 < r["hi"] and r["clusters"] == 3
    assert cluster_bootstrap_rate([1], [2])["lo"] == 0.5
