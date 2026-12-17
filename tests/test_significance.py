"""experiments/significance.py: block statistics reproduce the metrics of metrics.json, the paired
hierarchical bootstrap separates a better model from a copy of the same model, Holm's correction."""
import numpy as np
import pandas as pd

from dt_catgard.calibration.metrics import classification_metrics, expected_calibration_error
from dt_catgard.experiments.significance import (Comparator, block_stats, blocks_of, holm, metrics_from,
                                                 run_significance)


def _frame(rng, n_err, n_runs=2, seed=0):
    """Test windows of n_runs runs (the same windows for every seed): normal stretches and attack episodes
    of the four classes; n_err share of wrong predictions (attack windows called normal, normal windows
    called DDoS), drawn with the seed."""
    lengths = np.random.default_rng(12345).integers(30, 60, size=(n_runs, 10))
    r = np.random.default_rng(seed)
    rows, gid = [], 0
    for run in range(n_runs):
        for j, k in enumerate((0, 1, 0, 2, 0, 3, 0, 4, 0, 1)):
            n = int(lengths[run, j])
            for _ in range(n):
                y = k
                pred = k if r.random() > n_err else (0 if k else 1)
                p = np.full(5, 0.02)
                p[pred] = 0.92
                rows.append(dict(id=gid, run=run, tick=gid, y_true=y, y_pred=pred, anomaly=int(k != 0 and r.random() < 0.5),
                                 **{f"p_{c}": p[c] for c in range(5)}))
                gid += 1
            gid += 25            # windows dropped by the purge between parts / runs do not join blocks
    return pd.DataFrame(rows)


def test_block_stats_reproduce_the_metrics():
    df = _frame(None, 0.1)
    block, lab = blocks_of(df)
    assert len(lab) == 20 and lab[:3].tolist() == [0, 1, 0]
    st = block_stats(df, block, len(lab))
    m = metrics_from(st, np.ones((1, len(lab))))
    probs = df[[f"p_{c}" for c in range(5)]].to_numpy()
    ref = classification_metrics(df["y_true"].to_numpy(), probs, df["y_pred"].to_numpy())
    assert abs(m["macro_f1"][0] - ref["macro_f1"]) < 1e-12 and abs(m["fpr"][0] - ref["fpr"]) < 1e-12
    assert abs(m["ece"][0] - expected_calibration_error(probs, df["y_true"].to_numpy(), 15)) < 1e-9
    y, pred, an = df["y_true"].to_numpy(), df["y_pred"].to_numpy(), df["anomaly"].to_numpy().astype(bool)
    assert abs(m["detection"][0] - ((pred != 0) | an)[y != 0].mean()) < 1e-12


def test_paired_bootstrap_separates_models():
    good = {s: _frame(None, 0.02, seed=10 + s) for s in range(3)}
    bad = {s: g.assign(y_pred=np.where(np.random.default_rng(s).random(len(g)) < 0.25, 0, g["y_pred"]))
           for s, g in good.items()}
    comp = Comparator({"dtcatgard": good, "worse": bad, "copy": {s: g.copy() for s, g in good.items()}},
                      n_boot=400)
    r = comp.compare("dtcatgard", "worse", "macro_f1")
    assert r["diff"] > 0 and r["lo"] > 0 and r["p"] <= 0.01 and r["same_sign_seeds"] == 3
    same = comp.compare("dtcatgard", "copy", "macro_f1")
    assert same["diff"] == 0 and same["lo"] == 0 == same["hi"] and same["p"] == 1.0
    s = comp.summary("dtcatgard", "macro_f1")
    assert s["lo"] <= s["value"] <= s["hi"]


def test_holm():
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    assert holm([0.5]) == [0.5]


def test_run_significance_writes_tables(tmp_path):
    from dt_catgard.config import Config
    cfg = Config()
    cfg.paths.runs_dir = str(tmp_path / "runs")
    cfg.paths.results_dir = str(tmp_path / "res")
    cfg.data.dataset = "ds"
    for model, err in (("dtcatgard", 0.02), ("lstm", 0.15), ("ablation_R_no_twin", 0.05)):
        for s in range(3):
            d = tmp_path / "runs" / "ds" / model / f"seed_{s:02d}"
            d.mkdir(parents=True)
            _frame(None, err, seed=s).to_csv(d / "predictions.csv", index=False)
    out = run_significance(cfg, log=lambda *_: None, n_boot=200)
    text = (tmp_path / "res" / "ds" / "significance.md").read_text(encoding="utf-8")
    assert "DT-CATGARD против базовых моделей" in text and "без состояния двойника" in text
    fam = {r["b"]: r for r in out["families"]["baselines"] if r["metric"] == "macro_f1"}
    assert fam["lstm"]["diff"] > 0 and fam["lstm"]["p_holm"] >= fam["lstm"]["p"]
