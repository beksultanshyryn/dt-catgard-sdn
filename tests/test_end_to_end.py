"""End-to-end smoke test on a tiny synthetic data set with a tiny model:
generate -> twin -> split -> train 1 epoch -> calibrate -> evaluate -> files ->
report -> figures -> online pipeline. Checks wiring and file contracts, not quality."""
import json

import numpy as np
import pandas as pd
import pytest

from dt_catgard.config import load_config


@pytest.fixture(scope="module")
def tiny_cfg(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("e2e")
    return load_config("configs/demo.yaml", {
        "paths.data_dir": str(tmp / "data"), "paths.runs_dir": str(tmp / "runs"), "paths.results_dir": str(tmp / "res"),
        "data.dataset": "tiny", "data.generator.n_runs": 2, "data.generator.ticks_per_run": 1500,
        "data.generator.attack_duration_s": [6, 10], "data.generator.normal_gap_s": [6, 10],
        "model.hidden_dim": 16, "model.num_heads": 2, "model.tcn_channels": 16, "model.bilstm_hidden": 16,
        "model.attn_dim": 16, "model.forecast_hidden": 16, "train.epochs": 1, "train.batch_size": 64,
        "ensemble.size": 1})


def test_train_evaluate_report_figures_online(tiny_cfg):
    from dt_catgard.experiments.report import write_report
    from dt_catgard.figures.plots import draw_all
    from dt_catgard.pipeline.online import run_online_demo
    from dt_catgard.training.runner import prepare, run_seed

    prep = prepare(tiny_cfg, log=lambda *_: None)
    m = run_seed(prep, 0, log=lambda *_: None)
    out = prep.root / "dtcatgard" / "seed_00"
    for f in ("model.pt", "predictions.csv", "val_predictions.csv", "metrics.json", "record.json"):
        assert (out / f).exists(), f
    df = pd.read_csv(out / "predictions.csv")
    assert len(df) == len(prep.split.test)
    assert np.allclose(df[[f"p_{k}" for k in range(5)]].sum(axis=1), 1.0, atol=1e-4)
    rec = json.loads((out / "record.json").read_text())
    assert rec["split_digest"] == prep.split.digest() and len(rec["weights_sha256"]) == 64
    assert 0.0 <= m["argmax"]["macro_f1"] <= 1.0 and m["calibration"]["temperature"] > 0
    text = write_report(tiny_cfg, log=lambda *_: None)
    assert "DT-CATGARD" in text
    draw_all(tiny_cfg, log=lambda *_: None)
    s = run_online_demo(tiny_cfg, run_id=1, n_ticks=500, log=lambda *_: None)
    assert s["ticks"] == 500 and s["latency_total_ms"]["mean"] > 0


def test_baselines_on_every_input_of_dtcatgard(tiny_cfg):
    """train.baseline_inputs = full: the baselines get every input of DT-CATGARD, are saved as <model>_twin
    and get their own table; the window statistics of Random Forest do not depend on the batch size."""
    from dt_catgard.experiments.report import write_report
    from dt_catgard.models.baselines import baseline_inputs, window_stats
    from dt_catgard.data.windows import iterate_batches
    from dt_catgard.training.baselines import _stats, run_deep_baseline, run_random_forest
    from dt_catgard.training.runner import prepare

    cfg = tiny_cfg.replace(**{"train.baseline_inputs": "full"})
    prep = prepare(cfg, log=lambda *_: None)
    whole = window_stats(np.concatenate([baseline_inputs(b, "full").numpy()
                                         for b in iterate_batches(prep.data, prep.split.val, 4096)]))
    assert np.array_equal(_stats(prep, prep.split.val, batch=37), whole)
    run_deep_baseline(prep, "cnn1d", 0, log=lambda *_: None)
    run_random_forest(prep, 0, log=lambda *_: None, n_estimators=10)
    for m in ("cnn1d_twin", "random_forest_twin"):
        out = prep.root / m / "seed_00"
        assert (out / "predictions.csv").exists(), m
        assert json.loads((out / "record.json").read_text())["config"]["train"]["baseline_inputs"] == "full"
    n, e = prep.ds.node_x.shape[1], prep.ds.edge_x.shape[1]
    rf = json.loads((prep.root / "random_forest_twin" / "seed_00" / "metrics.json").read_text())
    assert rf["training"]["n_features"] == 5 * (n * 32 + e * 18 + 1)
    text = write_report(cfg, log=lambda *_: None)
    assert "## Базовые модели на входах DT-CATGARD" in text and "1D-CNN + двойник" in text
    assert text.count("| Обнаружено атак при FPR 1 % |") == 2                  # both comparison tables


def test_detected_at_fpr(tmp_path):
    """Detection at FPR 1 %: the threshold on 1 − p(normal) lets at most 1 % of the normal windows through;
    attack windows above it count as detected, whatever class they are given."""
    from dt_catgard.experiments.report import detected_at_fpr
    s_normal = np.arange(100) / 100.0                       # attack scores 0.00 ... 0.99 of 100 normal windows
    s_attack = np.r_[np.full(10, 0.995), np.full(10, 0.5)]  # 10 above every normal window, 10 in the middle
    y = np.r_[np.zeros(100, dtype=int), np.full(10, 1), np.full(10, 3)]
    d = tmp_path / "m" / "seed_00"
    d.mkdir(parents=True)
    pd.DataFrame(dict(y_true=y, p_0=1.0 - np.r_[s_normal, s_attack])).to_csv(d / "predictions.csv", index=False)
    assert detected_at_fpr(tmp_path, "m") == [0.5]
    assert detected_at_fpr(tmp_path, "m", fpr=0.5)[0] == 0.5   # threshold 0.5: the middle ones are not above it
    assert detected_at_fpr(tmp_path, "none") == []


def test_random_split_control(tiny_cfg, tmp_path):
    """data.split.mode = random: every valid window in exactly one part, ~70/10/20, no gap, so most test
    windows have a training window one tick away; recorded in split.json and in the report."""
    from dt_catgard.data.windows import valid_ends
    from dt_catgard.experiments.report import write_report
    from dt_catgard.training.runner import prepare

    cfg = tiny_cfg.replace(**{"data.split.mode": "random", "paths.runs_dir": str(tmp_path / "runs"),
                              "paths.results_dir": str(tmp_path / "res")})
    prep = prepare(cfg, log=lambda *_: None)
    sp = prep.split
    every = valid_ends(prep.ds, sp.window, sp.horizon)
    assert np.array_equal(np.sort(np.concatenate([sp.train, sp.val, sp.test])), every)
    assert all(np.all(np.diff(p) > 0) for p in (sp.train, sp.val, sp.test))
    assert abs(len(sp.train) / len(every) - 0.7) < 0.01 and abs(len(sp.test) / len(every) - 0.2) < 0.01
    tr = set(sp.train.tolist())
    assert np.mean([(t - 1 in tr) or (t + 1 in tr) for t in sp.test.tolist()]) > 0.8
    again = prepare(cfg, log=lambda *_: None).split
    assert again.digest() == sp.digest()                                   # fixed by data.split.random_seed
    js = json.loads((prep.root / "common" / "split.json").read_text())
    assert js["mode"] == "random" and js["random_seed"] == 0
    assert "Контрольное разбиение" in write_report(cfg, log=lambda *_: None)
    with pytest.raises(SystemExit):
        prepare(cfg.replace(**{"data.split.test_run": 0}), log=lambda *_: None)
    with pytest.raises(SystemExit):
        prepare(cfg.replace(**{"data.split.mode": "shuffled"}), log=lambda *_: None)


def test_training_survives_nonfinite_losses(tiny_cfg, monkeypatch):
    """Every loss of the first 15 batches is NaN: the steps are skipped, after 10 in a row the
    weights of the epoch start come back with half the learning rate, and training goes on."""
    import torch
    from dt_catgard.training import trainer as T
    from dt_catgard.training.runner import prepare
    real = T.classification_loss
    calls = {"n": 0}

    def poisoned(*a, **k):
        calls["n"] += 1
        out = real(*a, **k)
        return out * float("nan") if calls["n"] <= 15 else out
    monkeypatch.setattr(T, "classification_loss", poisoned)
    prep = prepare(tiny_cfg, log=lambda *_: None)
    lines = []
    res = T.train_model(prep.cfg, prep.data, prep.split, seed=0, log=lines.append)
    h = res.history[0]
    assert h["skipped_batches"] == 15 and h["restores"] == 1 and h["first_nonfinite"] == "cls"
    assert h["lr"] == tiny_cfg.train.lr / 2 and h["loss"] > 0
    assert all(torch.isfinite(p).all() for p in res.model.parameters())
    assert any("restored" in l for l in lines)


def test_training_names_the_backward_op_of_a_nan_gradient(tiny_cfg, monkeypatch):
    """A NaN that appears only in the backward pass (forward and loss finite, as on the stand):
    the step is skipped, the journal names the modules with NaN gradients as backward left them
    (not every parameter, as after clipping with a NaN norm) and, from a replay of the batch
    under anomaly detection, the backward function and the line of the forward pass."""
    import torch
    from dt_catgard.models import layers as L
    from dt_catgard.training import trainer as T
    from dt_catgard.training.runner import prepare
    real = L.TemporalAttention.forward
    calls = {"n": 0}

    def poisoned(self, h):
        calls["n"] += 1
        c, beta = real(self, h)
        if 3 <= calls["n"] <= 4:          # 3rd training batch and its replay: d sqrt(0) = inf, 0 * inf = NaN
            c = c + 0.0 * torch.sqrt(c - c.detach())
        return c, beta
    monkeypatch.setattr(L.TemporalAttention, "forward", poisoned)
    prep = prepare(tiny_cfg, log=lambda *_: None)
    lines = []
    res = T.train_model(prep.cfg, prep.data, prep.split, seed=0, log=lines.append)
    h = res.history[0]
    assert h["skipped_batches"] == 1 and h["restores"] == 0
    info = res.nonfinite_explained
    assert info["op"].startswith("SqrtBackward0")
    assert "tattn" in info["nan"] and "cls_head" in info["finite"]          # boundary of the NaN
    assert "gat.0" in info["nan"] and "cls_head" not in info["nan"]
    assert info["where"] and "models/detector.py" in info["where"]
    assert set(info["inputs"]) >= {"node", "edge"} and "lstm" in info["activations"]
    assert "NaN in " in h["first_nonfinite"] and "finite in " in h["first_nonfinite"]
    assert any("backward op: SqrtBackward0" in l for l in lines)
    assert all(torch.isfinite(p).all() for p in res.model.parameters())


def test_guarded_step_describes_gradients_before_clipping():
    import torch
    from dt_catgard.training.trainer import LAST_NONFINITE, guarded_step
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 2))
    opt = torch.optim.AdamW(model.parameters(), lr=0.1)
    x = torch.randn(8, 4)
    h = model[0](x)
    loss = model[1](h + 0.0 * torch.sqrt(h - h.detach())).sum()        # NaN only in the gradient of model.0
    assert not guarded_step(model, opt, loss, 1.0)
    assert LAST_NONFINITE["nan"] == ["0"] and LAST_NONFINITE["finite"] == ["1"]
    assert LAST_NONFINITE["max_abs_finite"] > 0 and LAST_NONFINITE["max_param"].startswith("1.")
    assert all(p.grad is None for p in model.parameters())
