"""experiments/online_stand.py: summary of algorithm 1 on a recorded stand run -- detection and its delay per
episode, policy changes, false alarms on normal traffic outside the episodes, freshness blocks, step times."""
import numpy as np
import pandas as pd

from dt_catgard.experiments.online_stand import summarise_stand


def _frame(n=200):
    df = pd.DataFrame(dict(tick=np.arange(n), label="Normal", action=None, response_applied=None, blocked=0,
                           synthesis_ms=np.nan, latency_total_ms=2.0, latency_response_ms=np.nan))
    df.loc[50:99, "label"] = "DDoS"
    df.loc[52:60, "action"] = "nsga2"
    df.loc[52, ["response_applied", "synthesis_ms", "latency_response_ms"]] = [True, 180.0, 185.0]
    df.loc[[150, 151], "action"] = "alert"          # one false-alarm series on normal traffic
    df.loc[170, "action"] = "monitor"               # not an acting level
    df.loc[30, "blocked"] = 1
    return df


def test_detection_delay_false_alarms_and_changes():
    eps = [dict(start=50, end=99, cls="DDoS", kind="syn", victim="h3")]
    s = summarise_stand(_frame(), eps, tick_s=0.1)
    assert s["episodes"] == 1 and s["episodes_detected"] == 1
    assert np.isclose(s["detection_delay_s"]["median"], 0.2)
    assert s["by_kind"]["DDoS:syn"] == dict(episodes=1, recognised=0, detected=1,
                                            median_delay_s=s["detection_delay_s"]["median"])
    assert s["policy_changes_per_episode"] == dict(median=1.0, max=1)
    # normal ticks outside [start, end + 5 s]: 0..49 and 150..199 = 10 s; ticks 150-151 are one series
    assert s["false_alarm_events"] == 1 and np.isclose(s["false_alarm_events_per_hour"], 360.0)
    assert s["policies_applied_on_normal"] == 0 and s["blocked_by_freshness"] == 1
    assert np.isclose(s["synthesis_ms"]["median"], 180.0) and np.isclose(s["latency_with_response_ms"]["median"], 185.0)


def test_missed_episode_has_no_delay():
    df = _frame()
    df["action"] = None
    df["synthesis_ms"] = np.nan
    s = summarise_stand(df, [dict(start=50, end=99, cls="PolicyViolation", kind="mirror", victim="h6")], tick_s=0.1)
    assert s["episodes_detected"] == 0 and s["detection_delay_s"] is None
    assert s["by_kind"]["PolicyViolation:mirror"]["median_delay_s"] is None
    assert s["false_alarm_events"] == 0 and s["synthesis_ms"] is None


def test_victim_localisation_counts_first_and_share():
    df = _frame()
    df["victim"] = None
    df.loc[52:55, "victim"] = "h3"
    df.loc[56:60, "victim"] = "s2"
    df["victim_host"] = "h4"
    df.loc[53:60, "victim_host"] = "h3"
    # DDoS: the host of the response context (victim_host) against the target
    s = summarise_stand(df, [dict(start=50, end=99, cls="DDoS", kind="syn", victim="h3")], tick_s=0.1)
    assert s["victim"] == {"DDoS": dict(episodes=1, first_correct=0, acting_ticks=9, correct_ticks=8)}
    # policy violation: the asset of the risk is right if it is the server or the switch with the changed policy
    s = summarise_stand(df, [dict(start=50, end=99, cls="PolicyViolation", kind="acl_bypass", victim="h3",
                                  switch="s2")], tick_s=0.1)
    assert s["victim"] == {"PolicyViolation": dict(episodes=1, first_correct=1, acting_ticks=9, correct_ticks=9)}
    # flow-table saturation has no single victim host: not scored
    s = summarise_stand(df, [dict(start=50, end=99, cls="FlowTableSaturation", kind="burst", victim="h5")], tick_s=0.1)
    assert s["victim"] == {}


def test_locate_victim_among_candidates():
    from dt_catgard.risk import locate_victim
    names = ["c0", "s1", "s2", "h1", "h2"]
    r = np.array([5.0, 9.0, 1.0, 2.0, 3.0])
    assert locate_victim(r, names) == "s1"
    assert locate_victim(r, names, candidates=[3, 4]) == "h2"
    assert locate_victim(r, names, normal_scale=np.array([1, 1, 1, 0.1, 1.0]), candidates=[3, 4]) == "h1"
    assert locate_victim(np.full(5, np.nan), names, candidates=[3, 4]) is None


def test_policy_scores_by_episode_class_and_on_normal():
    df = _frame()
    df["true_residual_risk_pct"] = np.nan
    df["true_legit_kept_pct"] = np.nan
    df.loc[52, ["true_residual_risk_pct", "true_legit_kept_pct"]] = [3.0, 97.0]
    df.loc[150, ["response_applied", "true_legit_kept_pct"]] = [True, 80.0]    # a false alarm that blocked
    s = summarise_stand(df, [dict(start=50, end=99, cls="DDoS", kind="syn", victim="h3")], tick_s=0.1)
    assert s["policy_scores"] == {"DDoS": [[3.0, 97.0]], "Normal": [[None, 80.0]]}
    assert s["policies_applied_on_normal"] == 1


def test_recognised_by_the_detector_apart_from_action():
    """An episode the ensemble names (pred = its class) counts as recognised even without an acting decision
    (the risk kept it below θ_R); a wrong class does not count; the delay is to the first such tick."""
    df = _frame()
    df["action"] = None
    df["pred"] = "Normal"
    df.loc[55:70, "pred"] = "DDoS"
    df.loc[52:54, "pred"] = "PolicyViolation"
    s = summarise_stand(df, [dict(start=50, end=99, cls="DDoS", kind="syn", victim="h3")], tick_s=0.1)
    assert s["episodes_recognised"] == 1 and s["episodes_detected"] == 0
    assert np.isclose(s["recognition_delay_s"]["median"], 0.5) and s["detection_delay_s"] is None
    assert s["by_kind"]["DDoS:syn"]["recognised"] == 1 and s["by_kind"]["DDoS:syn"]["detected"] == 0
    df["pred"] = "PolicyViolation"
    assert summarise_stand(df, [dict(start=50, end=99, cls="DDoS", kind="syn", victim="h3")],
                           tick_s=0.1)["episodes_recognised"] == 0


def test_resummarise_from_saved_decisions(tmp_path):
    """--resummarise: the summary again from decisions_<run>.csv.gz and the episodes of the run's scenario,
    keeping what only the replay knows (members, wall time) from the earlier summary.json."""
    import json
    from dt_catgard.config import Config
    from dt_catgard.experiments.online_stand import episodes_in_ticks, resummarise_online_stand
    run = tmp_path / "runs" / "r9"
    run.mkdir(parents=True)
    t0 = 1000.0
    events = [dict(event="run_start", t=t0, topology="fig3_1"),
              dict(event="attack_start", id=1, t=t0 + 5.0, victim="h3", params=dict(kind="syn"), **{"class": "DDoS"}),
              dict(event="attack_end", id=1, t=t0 + 9.95, **{"class": "DDoS"})]
    (run / "scenario.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n")
    eps = episodes_in_ticks(str(run), 0.1)
    assert eps == [dict(start=50, end=99, cls="DDoS", kind="syn", victim="h3", switch=None)]
    out = tmp_path / "out"
    out.mkdir()
    df = _frame()
    df["pred"] = "Normal"
    df.loc[51:60, "pred"] = "DDoS"
    df.to_csv(out / "decisions_r9.csv.gz", index=False, compression="gzip")
    (out / "summary.json").write_text(json.dumps([dict(run="r9", ticks=200, members=3, wall_time_s=12.5)]))
    res = resummarise_online_stand(Config(), str(tmp_path / "runs"), out=str(out), log=lambda *_: None)
    s = res["runs"][0]
    assert s["run"] == "r9" and s["members"] == 3 and s["wall_time_s"] == 12.5
    assert s["episodes_recognised"] == 1 and s["episodes_detected"] == 1 and s["false_alarm_events"] == 1
    text = (out / "summary.md").read_text()
    assert "Всего: распознано детектором 1 из 1 эпизодов, с действием или оповещением 1 из 1." in text
    assert "`risk.rule = lower_bound`" in text
