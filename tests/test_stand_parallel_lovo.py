"""stand/scripts/pjobs.py (commands N at a time, SERIAL ones alone) and lovo_summary.py (leave-one-variant-out
table from the per-kind metrics of training runs)."""
import importlib.util
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(REPO, "stand", "scripts", name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_pjobs(tmp_path):
    pj = _load("pjobs")
    out = tmp_path / "order.txt"
    cmds = ["sleep 0.3; echo a >> %s" % out, "echo b >> %s" % out, "SERIAL echo c >> %s" % out,
            "echo d >> %s; exit 3" % out]
    rc = pj.run(cmds, 2, str(tmp_path / "logs"))
    assert rc == 1                                            # the last one failed
    lines = out.read_text().split()
    assert sorted(lines[:2]) == ["a", "b"] and lines[2:] == ["c", "d"]   # c after a and b, d after c
    assert len(os.listdir(tmp_path / "logs")) == 4


def test_lovo_summary(tmp_path):
    ls = _load("lovo_summary")
    def metrics(path, same, flag):
        os.makedirs(path)
        json.dump({"by_variant": {"DDoS:http_flood": {"n": 400, "flag_rate": flag, "detected": max(same, flag),
                                                      "predicted": {"Normal": max(0.0, 0.9 - same), "DDoS": same,
                                                                    "FlowTableSaturation": 0.1}}},
                   "forecast_branch": {"fpr_clean_normal_test": 0.02}}, open(os.path.join(path, "metrics.json"), "w"))
    for k, (same, flag) in enumerate(((0.5, 0.8), (0.7, 0.6))):
        metrics(str(tmp_path / "lovo" / "DDoS_http_flood" / "ds" / "dtcatgard" / ("seed_%02d" % k)), same, flag)
    metrics(str(tmp_path / "full" / "dtcatgard" / "seed_00"), 0.95, 0.9)
    out = tmp_path / "s.md"
    assert ls.main(["--dataset", "ds", "--variants", "DDoS:http_flood", "--root", str(tmp_path / "lovo"),
                    "--full", str(tmp_path / "full"), "--out", str(out)]) == 0
    text = out.read_text(encoding="utf-8")
    assert "| DDoS:http_flood | 400 | без вида | 60.0 [50.0; 70.0] | 10.0 | 30.0 [20.0; 40.0] | 70.0 [60.0; 80.0] |" in text
    assert "| DDoS:http_flood | 400 | полная | 95.0 | 10.0 | 0.0 | 90.0 |" in text


def test_lovo_summary_all_episodes(tmp_path):
    """The table over every episode of the left-out kind (heldout_predictions.csv of each seed): episodes are
    runs of consecutive window ids, rates pooled over them, the share of episodes with half detected."""
    import pandas as pd
    from dt_catgard.schema import VARIANTS
    ls = _load("lovo_summary")
    v = VARIANTS.index("DDoS:http_flood")
    # two episodes of 4 windows (ids 10-13 and 50-53, one run) and an unrelated kind
    ids = [10, 11, 12, 13, 50, 51, 52, 53, 80]
    var = [v] * 8 + [VARIANTS.index("DDoS:syn")]
    for k, (pred, an) in enumerate((([1, 1, 0, 0, 0, 0, 0, 0, 1], [0, 0, 1, 1, 0, 0, 0, 0, 0]),
                                    ([1, 1, 1, 1, 0, 0, 0, 1, 1], [0, 0, 0, 0, 0, 0, 0, 0, 0]))):
        d = tmp_path / "lovo" / "DDoS_http_flood" / "ds" / "dtcatgard" / ("seed_%02d" % k)
        d.mkdir(parents=True)
        pd.DataFrame(dict(id=ids, run=0, tick=ids, y_true=1, y_pred=pred, anomaly=an, variant=var)).to_csv(
            d / "heldout_predictions.csv", index=False)
    out = tmp_path / "s.md"
    assert ls.main(["--dataset", "ds", "--variants", "DDoS:http_flood", "--root", str(tmp_path / "lovo"),
                    "--full", str(tmp_path / "none"), "--out", str(out)]) == 0
    text = out.read_text(encoding="utf-8")
    # episode 1: 4/4 detected in both seeds; episode 2: 0/4 and 1/4 -> pooled (4 + 0.5) / 8 = 56.25 %
    row = [ln for ln in text.splitlines() if ln.startswith("| DDoS:http_flood | 2 | 8 | 2 |")]
    assert row and "| 56.2 [" in row[0] and row[0].endswith("| 50 % |")
