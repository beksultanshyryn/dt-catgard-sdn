"""Algorithm 1 end to end on recorded stand runs: telemetry -> twin -> trained DT-CATGARD ensemble ->
calibration -> risk -> response decisions in the response module's twin state of the stand, with the
stability rules (2.18) of the response engine (reviewer questions 3.10, 10.7; section 3.x of the text).

For every chosen run of a series, its telemetry (run_replay.jsonl, else run.jsonl) is offered tick by tick
to OnlinePipeline as the twin would receive it (messages after their decision deadline go to the next
tick), and its raw snapshots (snapshots.jsonl.gz) are fed in time order to StandTwinState, which gives
the response context (aggregates, rules, tables) when the risk asks for a response. Decisions are made by
ResponseEngine with a dry-run adapter: the policy is recorded but not installed -- the recording does not
react to it, so the loop shows how the method decides on real stand traffic (detection delay, actions,
policy changes and holds, false alarms on normal traffic, freshness blocks, time per step, the asset it
names as the victim), not the effect of the policies on the network (that is the live experiment,
stand/scripts/responder.py). Every applied decision is also scored with the episode's ground truth on the
context it was decided on (label_aggregates; the suspicion the method sees stays label-free): the residual
risk and the share of legitimate traffic kept, and for decisions on normal traffic the share kept.

The runs should not have been used for training: by default the last runs of the series that lie entirely
in the test part of the data set's split.

    dtcg online-stand --config configs/stand_offline.yaml --set data.dataset=stand_v2_fig3_1 \\
        --runs-dir runs/stand/v2 [--runs r33 r34] [--out results/stand_v2_fig3_1/online_stand]

With --resummarise the summaries are made again from the saved decisions (decisions_<run>.csv.gz) of the
out directory, without replaying anything.
"""
from __future__ import annotations

import gzip
import json
import os
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ..config import Config
from ..data.stand import labels_from_scenario, read_messages, read_scenario
from ..data.windows import Scaler
from ..schema import CLASSES
from ..utils.repro import write_json

ACTING = ("template", "nsga2", "alert")
TAIL_S = 5.0          # an episode's traffic can still be seen this long after its end


def _test_runs(cfg: Config, runs_dir: str) -> Tuple[List[str], bool]:
    """(run directories, whether they lie entirely in the test part of the data set's split). If no run
    does (or there is no split), the last fifth of the runs -- which then overlap the training part."""
    root = Path(cfg.paths.runs_dir) / cfg.data.dataset / "common"
    meta_p = Path(cfg.paths.data_dir) / cfg.data.dataset / "meta.json"
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
    dirs = [str(d) for d in (meta.get("run_dirs") or [])]
    if not dirs:
        return [], False
    last = dirs[-max(1, len(dirs) // 5):]
    from ..data.store import TickDataset
    from ..data.windows import Split
    try:
        ds = TickDataset.load(str(Path(cfg.paths.data_dir) / cfg.data.dataset))
        sp = Split.load(str(root / "split.npz"))
    except Exception:          # noqa: BLE001 -- no split yet
        return last, False
    first_test = int(np.min(sp.test)) if len(sp.test) else ds.n_ticks
    out = []
    for i, d in enumerate(dirs):
        ticks = np.flatnonzero(ds.run_id == i)
        # windows do not cross runs: the first window of the run ends at its tick window - 1, and all of
        # them must be test windows
        if len(ticks) and ticks.min() + sp.window - 1 >= first_test:
            out.append(d)
    return (out, True) if out else (last, False)


def episodes_in_ticks(run_dir: str, tick_s: float) -> List[Dict]:
    """The attack episodes of a recorded run in ticks of its telemetry: start, end, class, kind, victim, switch."""
    from .response_stand import episodes_of
    events = read_scenario(os.path.join(run_dir, "scenario.jsonl"))
    t0 = float(next(e for e in events if e["event"] == "run_start")["t"])
    return [dict(start=int(np.ceil((e["t"] - t0) / tick_s)), end=int(np.floor((e["t_end"] - t0) / tick_s)),
                 cls=e["class"], kind=(e.get("params") or {}).get("kind"),
                 victim=e.get("victim") or (e.get("params") or {}).get("server"),
                 switch=(e.get("params") or {}).get("switch"))
            for e in episodes_of(events)]


def run_one(cfg: Config, run_dir: str, members, scaler: Scaler, node_scale, log: Callable[[str], None] = print) -> Dict:
    import torch
    from ..data.build import make_topology
    from ..pipeline.online import OnlinePipeline, offer_schedule
    from ..response import ResponseEngine, evaluate_ground_truth
    from ..response.adapter import DryRunAdapter
    from ..response.stand_context import StandTwinState
    from ..risk import locate_victim
    from .response_stand import episodes_of, inventory_for
    torch.set_num_threads(1)
    events = read_scenario(os.path.join(run_dir, "scenario.jsonl"))
    start = next(e for e in events if e["event"] == "run_start")
    warm = [e["t"] for e in events if e["event"] == "warmup_end"]
    t0 = float(start["t"])
    topo_name = start.get("topology") or "fig3_1"
    topo = make_topology(topo_name)
    tel = os.path.join(run_dir, "run_replay.jsonl")
    if not os.path.exists(tel):
        tel = os.path.join(run_dir, "run.jsonl")
    msgs = read_messages(tel)
    for m in msgs:
        m.timestamp -= t0
        m.received_at -= t0
    msgs = [m for m in msgs if m.tick >= 0]
    tick_s = cfg.telemetry.tick_ms / 1000.0
    n = max(m.tick for m in msgs) + 1
    sched = offer_schedule(msgs, n, tick_s, cfg.twin.deadline_ms)
    labels = labels_from_scenario(events, t0 + (np.arange(n) + 1) * tick_s)
    warm_tick = int(np.ceil((warm[0] - t0) / tick_s)) if warm else 0
    state = StandTwinState(inventory_for(topo_name, cfg.data.generator.tcam_capacity), topo)
    # episodes in ticks; for scoring a decision, an episode lasts until TAIL_S after its end (its traffic can
    # still be in flight and in the twin's rate window)
    ep_events = episodes_of(events)
    spans = [(int(np.ceil((e["t"] - t0) / tick_s)), int(np.floor((e["t_end"] - t0) / tick_s)), e) for e in ep_events]
    tail = int(round(TAIL_S / tick_s))

    def episode_at(tick: int):
        for s0, s1, e in spans:
            if s0 <= tick <= s1 + tail:
                return e
        return None
    engine = ResponseEngine(cfg.response, DryRunAdapter(), seed=cfg.seed, theta_on=cfg.risk.theta_r)
    hold = dict(last=None)
    last_b = dict(t=None)
    names = topo.node_names
    host_idx = [i for i, nm in enumerate(names) if nm in set(topo.hosts)]
    pipe_ref: Dict[str, object] = {}

    def host_victim() -> Optional[str]:
        """Target host of a DDoS attack for the response context: the host whose forecast residual deviates
        most from its normal level (the asset of the risk may be a switch or the controller)."""
        p = pipe_ref.get("pipe")
        r = getattr(p, "last_node_residual", None)
        return None if r is None else locate_victim(r, names, node_scale, candidates=host_idx)

    def builder(tick, assessment):
        if not state.ready():
            return None
        victim = assessment.victim
        if assessment.top_class == "DDoS" and victim not in topo.hosts:
            victim = host_victim()
        # the episode's labels only score the decision afterwards; the suspicion stays label-free
        ep = episode_at(tick)
        ctx, _ = state.context(dict(assessment.risks), assessment.top_class, victim, tick=tick, episode=ep)
        if ep is None:
            for f in ctx.flows:
                f.is_attack = False
        return ctx

    def update_baseline(tick):
        t = tick * tick_s
        if state.ready() and (last_b["t"] is None or t - last_b["t"] >= 0.3):
            state.update_baseline()
            last_b["t"] = t

    builder.update_baseline = update_baseline   # type: ignore[attr-defined]

    def responder(ctx, level, now):
        # (2.18): a policy is held at least dwell_s; no new decision while it is held
        if hold["last"] is not None and now - hold["last"] < cfg.response.dwell_s:
            return dict(applied=False, reason="policy held (2.18)", n_rules=0, synthesis_ms=None, level=level)
        hold["last"] = now
        d = engine.respond(ctx, level, now)
        rules = getattr(d, "rules", []) or []
        out = dict(applied=bool(d.applied), reason=d.reason, note=d.note, n_rules=len(rules), synthesis_ms=d.synthesis_ms,
                   level=level, version=d.version)
        if d.applied and rules and all(f.is_attack is not None for f in ctx.flows):
            # ground truth of the decided policy on the context it was decided on (not installed)
            none = evaluate_ground_truth([], ctx, cfg.response)
            pol = evaluate_ground_truth(rules, ctx, cfg.response)
            attack = any(f.is_attack and f.pkt_rate > 0 for f in ctx.flows)
            out.update(true_residual_risk_pct=pol["residual_risk_pct"] if attack else None,
                       true_legit_kept_pct=(100.0 * pol["legit_gbps"] / none["legit_gbps"]
                                            if none["legit_gbps"] > 0 else None))
        return out

    responder.observe = engine.observe_risk     # type: ignore[attr-defined]
    pipe = OnlinePipeline(cfg, topo, scaler, members, node_scale, responder, builder)
    pipe_ref["pipe"] = pipe
    raw = os.path.join(run_dir, "snapshots.jsonl.gz")
    fh = gzip.open(raw, "rt", encoding="utf-8")
    pending_line = None
    rows = []
    t_wall = time.perf_counter()
    for t in range(n):
        t_end = t0 + (t + 1) * tick_s
        while True:                              # snapshots up to the end of this tick
            line = pending_line if pending_line is not None else fh.readline()
            pending_line = None
            if not line:
                break
            d = json.loads(line)
            snap = d.get("snapshot", d)
            if float(snap["timestamp"]) > t_end:
                pending_line = line
                break
            state.feed(snap)
        r = pipe.step(t, sched[t], now=t * tick_s)
        if t < warm_tick:
            continue
        a = r.assessment
        resp = r.response or {}
        rows.append(dict(tick=t, label=CLASSES[int(labels[t])], status=r.status, freshness=round(r.freshness, 4),
                         pred=None if r.probs is None else CLASSES[int(np.argmax(r.probs))],
                         p_max=None if r.probs is None else round(float(r.probs.max()), 4), u=round(r.u, 4),
                         anomaly=int(r.anomaly), victim=None if a is None else a.victim, victim_host=host_victim(),
                         R=None if a is None else round(a.R, 4), R_low=None if a is None else round(a.R_low, 4),
                         top_class=None if a is None else a.top_class,
                         level=None if a is None else a.level, action=None if a is None else a.action,
                         blocked=None if a is None else int(a.blocked),
                         response_applied=resp.get("applied"), response_reason=resp.get("reason"),
                         response_note=resp.get("note"),
                         response_rules=resp.get("n_rules"), synthesis_ms=resp.get("synthesis_ms"),
                         true_residual_risk_pct=resp.get("true_residual_risk_pct"),
                         true_legit_kept_pct=resp.get("true_legit_kept_pct"),
                         latency_total_ms=round(r.latency_ms.get("total", np.nan), 3),
                         latency_model_ms=round(r.latency_ms.get("model", np.nan), 3),
                         latency_response_ms=round(r.latency_ms.get("response", np.nan), 3)))
    fh.close()
    df = pd.DataFrame(rows)
    summary = summarise_stand(df, episodes_in_ticks(run_dir, tick_s), tick_s)
    summary.update(run=os.path.basename(run_dir.rstrip("/")), ticks=int(n), members=len(members),
                   wall_time_s=time.perf_counter() - t_wall)
    return dict(summary=summary, decisions=df)


def _victim_target(ep: Dict, hit: pd.DataFrame):
    """(column of the named node, the right answers) for victim localisation, or (None, None): DDoS -- the
    target host (column victim_host: the host the response context uses); policy violation -- the
    protected server or the switch whose policy was changed (column victim: the asset of the risk)."""
    if ep["cls"] == "DDoS" and ep.get("victim"):
        col = "victim_host" if "victim_host" in hit else "victim"
        return (col, {ep["victim"]}) if col in hit else (None, None)
    if ep["cls"] == "PolicyViolation" and "victim" in hit:
        right = {x for x in (ep.get("victim"), ep.get("switch")) if x}
        return ("victim", right) if right else (None, None)
    return None, None


def summarise_stand(df: pd.DataFrame, eps: List[Dict], tick_s: float) -> Dict:
    """Per run: episodes the detector recognised (the ensemble names the episode's class in at least one
    tick of it) and the delay of the first such tick, apart from the episodes with an acting decision
    (template / NSGA-II / alert: what the risk (2.12)-(2.13) makes of it) and the delay of the first, by kind;
    policy changes per episode; false-alarm series on normal traffic outside the episodes (and 5 s after
    them); freshness blocks; step times. Victim localisation (_victim_target): whether the node named at the
    first acting tick of an episode is right, and the share of acting ticks that name it."""
    det, delays, by_kind = 0, [], {}
    rec, rec_delays = 0, []
    changes_ep = []
    vic: Dict[str, List[int]] = {}
    for ep in eps:
        seg = df[(df.tick >= ep["start"]) & (df.tick <= ep["end"])]
        named_cls = seg[seg["pred"] == ep["cls"]] if "pred" in seg.columns else seg.iloc[0:0]
        if len(named_cls):
            rec += 1
            rec_delays.append((int(named_cls.tick.iloc[0]) - ep["start"]) * tick_s)
        hit = seg[seg["action"].isin(ACTING)]
        ok = bool(len(hit))
        if ok:
            det += 1
            delays.append((int(hit.tick.iloc[0]) - ep["start"]) * tick_s)
            col, right = _victim_target(ep, hit)
            if col is not None:
                v = vic.setdefault(ep["cls"], [0, 0, 0, 0])
                named = hit[col].astype(object)
                v[0] += 1
                v[1] += int(named.iloc[0] in right)
                v[2] += len(hit)
                v[3] += int(named.isin(list(right)).sum())
        changes_ep.append(int(seg["response_applied"].fillna(False).astype(bool).sum()))
        k = by_kind.setdefault(f"{ep['cls']}:{ep['kind']}", dict(episodes=0, recognised=0, detected=0, delays=[]))
        k["episodes"] += 1
        k["recognised"] += int(len(named_cls) > 0)
        k["detected"] += int(ok)
        if ok:
            k["delays"].append(delays[-1])
    tail = int(round(TAIL_S / tick_s))
    in_ep = np.zeros(len(df), dtype=bool)
    scores: Dict[str, List[List[Optional[float]]]] = {}      # class -> [true residual risk %, legit kept %]
    applied = df["response_applied"].fillna(False).astype(bool) if "response_applied" in df else None
    for ep in eps:
        span = ((df.tick >= ep["start"]) & (df.tick <= ep["end"] + tail)).to_numpy()
        in_ep |= span
        if applied is not None and "true_residual_risk_pct" in df:
            for _, row in df[span & applied.to_numpy()].iterrows():
                scores.setdefault(ep["cls"], []).append([_num(row["true_residual_risk_pct"]),
                                                         _num(row["true_legit_kept_pct"])])
    normal = df[(df.label == "Normal") & ~in_ep]
    if applied is not None and "true_legit_kept_pct" in df:
        for _, row in normal[applied[normal.index]].iterrows():
            scores.setdefault("Normal", []).append([None, _num(row["true_legit_kept_pct"])])
    ticks = normal[normal["action"].isin(ACTING)].tick.to_numpy()
    events = 1 + int((np.diff(ticks) > int(2.0 / tick_s)).sum()) if len(ticks) else 0
    hours = len(normal) * tick_s / 3600.0
    lat = df["latency_total_ms"].dropna().to_numpy()
    resp_lat = df.loc[df["synthesis_ms"].notna(), "latency_response_ms"].dropna().to_numpy()
    applied_normal = int(normal["response_applied"].fillna(False).astype(bool).sum())
    return dict(
        episodes=len(eps), episodes_recognised=rec,
        recognition_delay_s=dict(median=float(np.median(rec_delays)), p95=float(np.percentile(rec_delays, 95)))
        if rec_delays else None,
        episodes_detected=det,
        detection_delay_s=dict(median=float(np.median(delays)), p95=float(np.percentile(delays, 95))) if delays else None,
        by_kind={k: dict(episodes=v["episodes"], recognised=v["recognised"], detected=v["detected"],
                         median_delay_s=float(np.median(v["delays"])) if v["delays"] else None)
                 for k, v in sorted(by_kind.items())},
        actions=df["action"].value_counts(dropna=True).to_dict(),
        policy_changes_per_episode=dict(median=float(np.median(changes_ep)) if changes_ep else None,
                                        max=int(max(changes_ep)) if changes_ep else None),
        policies_applied_on_normal=applied_normal,
        false_alarm_events=events, false_alarm_events_per_hour=round(events / hours, 2) if hours else None,
        normal_acting_tick_share=float(normal["action"].isin(ACTING).mean()) if len(normal) else None,
        blocked_by_freshness=int(df["blocked"].fillna(0).sum()),
        latency_step_ms=dict(mean=float(lat.mean()), p95=float(np.percentile(lat, 95))) if len(lat) else None,
        latency_with_response_ms=dict(median=float(np.median(resp_lat)), p95=float(np.percentile(resp_lat, 95)))
        if len(resp_lat) else None,
        synthesis_ms=dict(median=float(df["synthesis_ms"].dropna().median()))
        if df["synthesis_ms"].notna().any() else None,
        victim={c: dict(episodes=v[0], first_correct=v[1], acting_ticks=v[2], correct_ticks=v[3])
                for c, v in sorted(vic.items())},
        policy_scores=scores,
    )


def _num(x) -> Optional[float]:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def _worker(args):
    cfg, run_dir = args
    import torch
    from ..pipeline.online import load_members, node_normal_scale
    torch.set_num_threads(1)
    root = Path(cfg.paths.runs_dir) / cfg.data.dataset
    scaler = Scaler.from_dict(json.loads((root / "common" / "scaler.json").read_text()))
    members = load_members(cfg, root, cfg.ensemble.size)
    return run_one(cfg, run_dir, members, scaler, node_normal_scale(root))


def _provenance(cfg: Config, runs_dir: str, names: Sequence[str], chosen: bool) -> str:
    if chosen:
        return "прогоны выбраны вручную (--runs)"
    test, in_test = _test_runs(cfg, runs_dir)
    if in_test and set(names) <= {os.path.basename(str(d).rstrip("/")) for d in test}:
        return "прогоны целиком из тестовой части разбиения: модели их не видели"
    return ("ни один прогон не лежит целиком в тестовой части — взята последняя пятая часть прогонов, они "
            "пересекаются с обучением")


def run_online_stand(cfg: Config, runs_dir: str, runs: Optional[Sequence[str]] = None, out: Optional[str] = None,
                     jobs: Optional[int] = None, log: Callable[[str], None] = print) -> Dict:
    from multiprocessing import get_context
    root = Path(cfg.paths.runs_dir) / cfg.data.dataset
    if not list((root / "dtcatgard").glob("seed_*/model.pt")):
        raise SystemExit(f"no trained DT-CATGARD models under {root}; run `dtcg train` first")
    if runs:
        dirs = [os.path.join(runs_dir, r) for r in runs]
    else:
        chosen, in_test = _test_runs(cfg, runs_dir)
        names = {os.path.basename(str(d).rstrip("/")) for d in chosen}
        dirs = sorted((os.path.join(runs_dir, r) for r in names), key=lambda d: (len(d), d))
        if not in_test:
            log("!!! no run lies entirely in the test part of the split: replaying the last runs, which overlap "
                "the training part")
    dirs = [d for d in dirs if os.path.exists(os.path.join(d, "snapshots.jsonl.gz"))]
    if not dirs:
        raise SystemExit("no runs with telemetry and snapshots.jsonl.gz to replay")
    out_dir = Path(out or (Path(cfg.paths.results_dir) / cfg.data.dataset / "online_stand"))
    out_dir.mkdir(parents=True, exist_ok=True)
    log(f"algorithm 1 on {len(dirs)} recorded runs: {', '.join(os.path.basename(d) for d in dirs)}")
    jobs = jobs or max(1, min(len(dirs), (os.cpu_count() or 2) // 2))
    with get_context("spawn").Pool(jobs) as pool:
        results = pool.map(_worker, [(cfg, d) for d in dirs])
    summaries = []
    for d, res in zip(dirs, results):
        name = os.path.basename(d.rstrip("/"))
        res["decisions"].to_csv(out_dir / f"decisions_{name}.csv.gz", index=False, compression="gzip")
        summaries.append(res["summary"])
        s = res["summary"]
        log(f"  {name}: recognised {s['episodes_recognised']}/{s['episodes']}, acted on {s['episodes_detected']}, "
            f"delay {(s['detection_delay_s'] or {}).get('median')} s, false alarms/h "
            f"{s['false_alarm_events_per_hour']}, actions {s['actions']}")
    names = [os.path.basename(d.rstrip("/")) for d in dirs]
    return write_summary(cfg, out_dir, summaries, _provenance(cfg, runs_dir, names, bool(runs)), log)


def resummarise_online_stand(cfg: Config, runs_dir: str, out: Optional[str] = None,
                             log: Callable[[str], None] = print) -> Dict:
    """The summaries again from the decisions saved by an earlier run (decisions_<run>.csv.gz in the out
    directory) and the episodes of the runs' scenarios -- nothing is replayed. What only the replay knows
    (ticks, ensemble members, wall time) is taken over from its summary.json."""
    out_dir = Path(out or (Path(cfg.paths.results_dir) / cfg.data.dataset / "online_stand"))
    files = sorted(out_dir.glob("decisions_*.csv.gz"), key=lambda p: (len(p.name), p.name))
    if not files:
        raise SystemExit(f"no decisions_*.csv.gz under {out_dir}")
    prev = {}
    if (out_dir / "summary.json").exists():
        prev = {x.get("run"): x for x in json.loads((out_dir / "summary.json").read_text())}
    tick_s = cfg.telemetry.tick_ms / 1000.0
    summaries, names = [], []
    for f in files:
        name = f.name[len("decisions_"):-len(".csv.gz")]
        df = pd.read_csv(f)
        s = summarise_stand(df, episodes_in_ticks(os.path.join(runs_dir, name), tick_s), tick_s)
        p = prev.get(name, {})
        s.update(run=name, ticks=p.get("ticks", int(len(df))), members=p.get("members"), wall_time_s=p.get("wall_time_s"))
        summaries.append(s)
        names.append(name)
    log(f"summaries of algorithm 1 from the saved decisions of {len(files)} runs in {out_dir}")
    return write_summary(cfg, out_dir, summaries, _provenance(cfg, runs_dir, names, False), log)


def write_summary(cfg: Config, out_dir: Path, summaries: List[Dict], provenance: str,
                  log: Callable[[str], None] = print) -> Dict:
    write_json(str(out_dir / "summary.json"), summaries)
    n_members = summaries[0].get("members") if summaries else None
    n_ep = sum(s["episodes"] for s in summaries)
    n_rec = sum(s.get("episodes_recognised", 0) for s in summaries)
    n_act = sum(s["episodes_detected"] for s in summaries)
    L = [f"# Алгоритм 1 целиком на записанных прогонах стенда: {cfg.data.dataset}", "",
         "Телеметрия прогона подаётся по тактам так, как её получал бы двойник (сообщение, пришедшее позже срока "
         f"{cfg.twin.deadline_ms:g} мс после конца такта, идёт в следующий такт); ансамбль из {n_members} обученных "
         f"моделей, калибровка, риск (2.12)-(2.13) по правилу `risk.rule = {cfg.risk.rule}`, уровни реагирования и "
         "правила устойчивости (2.18). Политики не "
         "устанавливаются (запись на них не реагирует): это проверка решений метода, а не их действия "
         f"(действие политик — живая серия с stand/scripts/responder.py). Прогоны: {provenance}.", "",
         "«Распознано детектором» — эпизоды, в которых ансамбль хотя бы в одном такте назвал класс эпизода. "
         "«С действием или оповещением» — эпизоды, в которых алгоритм 1 назначил шаблон, NSGA-II или оповещение "
         "оператору: это решение зависит не только от детектора, но и от риска (2.12)-(2.13) — весов классов, "
         "ценности активов и порогов, заданных администратором. Задержка — до первого такта с действием или "
         "оповещением.", "",
         f"Всего: распознано детектором {n_rec} из {n_ep} эпизодов, с действием или оповещением {n_act} из {n_ep}.", "",
         "| Прогон | распознано детектором | с действием или оповещением | задержка, с (медиана / p95) | "
         "действий: шаблон / NSGA-II / оповещение | смен политики за эпизод (медиана / макс.) | ложных серий в час | "
         "политик на норме | заблокировано по актуальности | шаг, мс (среднее / p95) | синтез, мс (медиана) |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in summaries:
        dd = s["detection_delay_s"] or {}
        a = s["actions"]
        pc = s["policy_changes_per_episode"]
        ls = s["latency_step_ms"] or {}
        L.append(f"| {s['run']} | {s.get('episodes_recognised', '—')} из {s['episodes']} | "
                 f"{s['episodes_detected']} из {s['episodes']} | "
                 f"{dd.get('median', float('nan')):.2f} / {dd.get('p95', float('nan')):.2f} | "
                 f"{a.get('template', 0)} / {a.get('nsga2', 0)} / {a.get('alert', 0)} | {pc['median']} / {pc['max']} | "
                 f"{s['false_alarm_events_per_hour']} | {s['policies_applied_on_normal']} | {s['blocked_by_freshness']} | "
                 f"{ls.get('mean', float('nan')):.1f} / {ls.get('p95', float('nan')):.1f} | "
                 f"{(s['synthesis_ms'] or {}).get('median', float('nan')):.0f} |")
    kinds: Dict[str, List[int]] = {}
    for s in summaries:
        for k, v in s["by_kind"].items():
            e = kinds.setdefault(k, [0, 0, 0])
            e[0] += v["episodes"]
            e[1] += v.get("recognised", 0)
            e[2] += v["detected"]
    L += ["", "По видам атак (распознано детектором / с действием или оповещением / эпизодов): "
          + "; ".join(f"{k} {v[1]}/{v[2]}/{v[0]}" for k, v in sorted(kinds.items())), ""]
    vic: Dict[str, List[int]] = {}
    for s in summaries:
        for c, v in (s.get("victim") or {}).items():
            e = vic.setdefault(c, [0, 0, 0, 0])
            for j, k in enumerate(("episodes", "first_correct", "acting_ticks", "correct_ticks")):
                e[j] += v[k]
    if vic:
        L += ["Локализация жертвы: узел с наибольшим отклонением остатка прогноза от его нормального уровня. "
              "DDoS — среди узлов-хостов (этот хост получает контекст реагирования), верно, если это атакуемый "
              "хост; нарушение политики — среди всех узлов (актив в оценке риска), верно, если это защищаемый "
              "сервер или коммутатор, в котором изменена политика.", "",
              "| Класс | эпизодов с действием | жертва верна в первом такте действия | доля тактов действия с верной жертвой |",
              "|---|---|---|---|"]
        for c, (n_ep, first, ticks, ok) in sorted(vic.items()):
            L.append(f"| {c} | {n_ep} | {first} из {n_ep} ({100.0 * first / max(n_ep, 1):.1f} %) | "
                     f"{100.0 * ok / max(ticks, 1):.1f} % |")
        L.append("")
    pooled: Dict[str, List[List[Optional[float]]]] = {}
    for sm in summaries:
        for c, v in (sm.get("policy_scores") or {}).items():
            pooled.setdefault(c, []).extend(v)
    if pooled:
        def q(vals):
            v = np.asarray([x for x in vals if x is not None], dtype=float)
            if not len(v):
                return "—"
            return "%.1f [%.1f; %.1f]" % (np.median(v), np.percentile(v, 25), np.percentile(v, 75))
        L += ["Политики, которые алгоритм решил применить, на том состоянии двойника, на котором они решены "
              "(разметка эпизода; политика не установлена, поэтому каждое следующее решение — снова на "
              "состоянии без ответа): остаточный риск и сохранённый легитимный трафик (доля от трафика без "
              "ответа), медиана [квартили] по решениям. «Норма» — решения вне эпизодов (ложные срабатывания).", "",
              "| Класс эпизода | решений | остаточный риск, % | сохранено легитимного, % |", "|---|---|---|---|"]
        order = [c for c in CLASSES[1:] if c in pooled] + (["Normal"] if "Normal" in pooled else [])
        for c in order:
            v = pooled[c]
            L.append(f"| {c} | {len(v)} | {q([x[0] for x in v]) if c != 'Normal' else '—'} | {q([x[1] for x in v])} |")
        L.append("")
    text = "\n".join(L)
    (out_dir / "summary.md").write_text(text, encoding="utf-8")
    log(f"saved {out_dir / 'summary.md'}")
    print(text)
    return dict(runs=summaries)
