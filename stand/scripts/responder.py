"""Response on the live stand: the twin's prediction of a policy against what the network shows after it is
installed (reviewer questions 3.5, 3.9/10.7, 3.10).

Runs next to the collector during a stand run (stand/scripts/run_stand.sh with DTCG_RESPOND=1; the Ryu
app then also sends every snapshot here, DTCG_MIRROR). It keeps the twin state of the response module
(dt_catgard.response.stand_context.StandTwinState) from the snapshot stream and follows the scenario
log. DELAY_S after the start of every attack episode it takes the episode's class and victim as the
detected threat (the detector is not part of this experiment: the twin's prediction is checked on a
known threat), builds the ResponseContext with label-free suspicion, chooses a policy with the method of
the episode -- the methods take turns over the episodes (--methods, default nsga2,greedy,none: NSGA-II
with the knee of (2.17), greedy blocking, and no response as the control) -- installs it through the
Ryu REST API (POST /dtcg/policy) and logs, to responses.jsonl:

  * the policy (rules), the synthesis time, the time of the REST call and of its answer;
  * the twin's prediction for the policy on the context: residual risk f1, latency f2, TCAM fill f3 (and
    per switch), legitimate throughput f4, share of the threat removed, load of every link;
  * the same evaluation with the episode's ground truth (which aggregates are the attack), for scoring;
  * the context: aggregates (key, rates, suspicion, attack or not), table fill, unapproved rules.

At the end of the episode (+ --hold-after) the policy is rolled back (POST /dtcg/rollback to version 0),
so that the next normal stretch is as without response. stand/scripts/response_eval.py compares the
prediction with the measured state after installation from the run's snapshots.jsonl.gz.

    python stand/scripts/responder.py --listen 127.0.0.1:9501 --scenario runs/stand/r01/scenario.jsonl \\
        --topology fig3_1 --out runs/stand/r01/responses.jsonl [--ryu http://127.0.0.1:8080] [--delay 5]
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import socket
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
if os.path.join(REPO, "src") not in sys.path:
    sys.path.insert(0, os.path.join(REPO, "src"))

from dt_catgard.collector.snapshot import Reassembler, loads  # noqa: E402
from dt_catgard.config import load_config  # noqa: E402
from dt_catgard.data.build import make_topology  # noqa: E402
from dt_catgard.response import (PolicyEvaluator, RyuRestAdapter, evaluate_ground_truth, generate_candidates,  # noqa: E402
                                 greedy, policy_rules, run_nsga2, select_template)
from dt_catgard.response.engine import level2_selection  # noqa: E402
from dt_catgard.response.rules import rule_to_json  # noqa: E402
from dt_catgard.response.stand_context import StandTwinState, label_aggregates  # noqa: E402
from dt_catgard.schema import CLASSES  # noqa: E402

DELAY_S = 5.0
QUIET_AFTER_S = 12.0
RISK_CLASS, RISK_OTHER = 0.55, 0.02


def choose(method, ctx, cfg, seed):
    """(rules, synthesis ms, note) of a method on a context. For nsga2 the note is the outcome of the
    selection guard of the engine (response.engine.level2_selection): "knee" (of the admissible front),
    "template fallback" (no admissible policy on the front, the level-1 template verifies and is admissible)
    or "no admissible policy" (nothing installed: an alert for the operator); the knee is not re-verified
    here, as before."""
    t0 = time.perf_counter()
    if method == "none":
        return [], 0.0, "control: no response"
    if method == "template":
        tpl = select_template(ctx, cfg)
        return list(tpl.rules), 1000.0 * (time.perf_counter() - t0), tpl.reason
    cands = generate_candidates(ctx, max_candidates=getattr(cfg, "max_candidates", 40))
    if not cands:
        return [], 1000.0 * (time.perf_counter() - t0), "no candidate rules"
    ev = PolicyEvaluator(ctx, cands, cfg, seed=seed)
    if method == "greedy":
        g = greedy(ev, cfg)
        return policy_rules(g.bits, cands), 1000.0 * (time.perf_counter() - t0), "greedy"
    # nsga2 -- the selection rule of the config; nsga2k / nsga2r -- the knee (2.17) / the knee among the policies
    # predicted to recover (2.17', selection = knee_recovery), to compare both rules within one series
    if method in ("nsga2k", "nsga2r"):
        cfg = dataclasses.replace(cfg, selection="knee" if method == "nsga2k" else "knee_recovery")
    res = run_nsga2(ev, cfg, seed=seed)
    rules, note, _, _, _ = level2_selection(ctx, cfg, ev, res, cands, seed=seed, reverify=False)
    if method in ("nsga2k", "nsga2r") and note == "knee":
        note = "knee" if method == "nsga2k" else "knee_recovery"
    return rules, 1000.0 * (time.perf_counter() - t0), note


def predict(ctx, rules, cfg):
    ev = PolicyEvaluator(ctx, list(rules), cfg, seed=0)
    X = np.ones((1, len(rules)), dtype=bool)
    r = ev.evaluate(X, replay=False)
    removed = ev._act(X).removed[0] if len(rules) else np.zeros(len(ctx.flows))   # share removed per aggregate
    risk_sum = max(sum(ctx.risks.values()), 1e-12)
    return dict(residual_risk_pct=float(100.0 * r.F[0, 0] / risk_sum), latency_ms=float(r.F[0, 1]),
                removed=[round(float(x), 4) for x in removed],
                base_latency_ms=float(ctx.base_latency_ms), tcam_fill=float(r.F[0, 2]),
                tcam_fill_by_switch=dict(zip(ev.sw_names, r.tcam_fill[0].tolist())),
                legit_mbps=float(r.legit_bps[0] / 1e6), mitigation=float(r.mitigation[0]),
                feasible=bool(r.feasible[0]), violation=float(r.violation[0]),
                link_mbps={f"{l.u}>{l.v}": float(x / 1e6) for l, x in zip(ctx.links, r.link_load[0])})


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--listen", default="127.0.0.1:9501")
    ap.add_argument("--scenario", required=True)
    ap.add_argument("--topology", default="fig3_1")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ryu", default="http://127.0.0.1:8080")
    ap.add_argument("--config", default=os.path.join(REPO, "configs", "stand.yaml"))
    ap.add_argument("--delay", type=float, default=DELAY_S)
    ap.add_argument("--hold-after", type=float, default=1.0)
    ap.add_argument("--methods", default="nsga2,greedy,none")
    ap.add_argument("--dry-run", action="store_true", help="choose and log, do not install")
    ap.add_argument("--rotate-by-seed", action="store_true",
                    help="offset the cycle of methods by the run seed, so that with a fixed order of episodes "
                         "(run_scenario.py --episodes, series v2x) every kind gets every method over the runs")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    topo = make_topology(args.topology)
    from dt_catgard.experiments.response_stand import inventory_for
    inv = inventory_for(args.topology, cfg.data.generator.tcam_capacity)
    state = StandTwinState(inv, topo)
    adapter = RyuRestAdapter(args.ryu, timeout_s=5.0)
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    offset = 0                      # --rotate-by-seed: set at run_start
    host, _, port = args.listen.rpartition(":")
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 16 * 1024 * 1024)
    sock.bind((host or "127.0.0.1", int(port)))
    sock.settimeout(0.05)
    reasm = Reassembler()
    out = open(args.out, "a", encoding="utf-8")

    def log(rec):
        out.write(json.dumps(rec) + "\n")
        out.flush()

    scen_pos, plan, active, spans = 0, [], {}, []
    pending = []          # (t_respond, episode)
    rollbacks = []        # (t_rollback, episode id)
    n_resp, last_b, last_scan = 0, None, 0.0
    run_ended = False
    log(dict(event="responder_start", t=time.time(), methods=methods, delay_s=args.delay, dry_run=args.dry_run))
    while True:
        now = time.time()
        # ---- scenario log (attack episodes)
        if now - last_scan >= 0.2 and os.path.exists(args.scenario):
            last_scan = now
            with open(args.scenario, "r", encoding="utf-8") as fh:
                fh.seek(scen_pos)
                chunk = fh.read()
                cut = chunk.rfind("\n") + 1
                scen_pos += len(chunk[:cut].encode("utf-8"))
            for line in chunk[:cut].splitlines():
                if not line.strip():
                    continue
                e = json.loads(line)
                if e["event"] == "run_start":
                    plan = e.get("plan") or []
                    if args.rotate_by_seed:
                        offset = int(e.get("seed") or 0) % max(1, len(methods))
                elif e["event"] == "attack_start":
                    k = int(e.get("id", 0)) - 1
                    dur = float(plan[k][2]) if 0 <= k < len(plan) else 0.0
                    e["duration"] = dur
                    active[e["id"]] = e
                    spans.append([e["t"] - 1.0, e["t"] + dur + QUIET_AFTER_S])
                    if dur > args.delay + 1.0:
                        pending.append((e["t"] + args.delay, e))
                elif e["event"] == "attack_end":
                    ep = active.pop(e.get("id"), None)
                    if ep is not None:
                        for sp in spans:
                            if sp[0] == ep["t"] - 1.0:
                                sp[1] = e["t"] + QUIET_AFTER_S
                        rollbacks.append((e["t"] + args.hold_after, e.get("id")))
                elif e["event"] in ("run_end", "run_discarded"):
                    run_ended = True
        # ---- snapshots: everything that has arrived (the socket buffer holds a few seconds of them)
        for _ in range(2000):
            try:
                data, _ = sock.recvfrom(65535)
            except socket.timeout:
                break
            except OSError:
                break
            try:
                text = reasm.feed(data)
            except ValueError:
                continue
            if text is None:
                sock.settimeout(0.0)           # more chunks of this snapshot are probably waiting
                continue
            state.feed(loads(text))
            t = state.t
            if state.ready() and not any(a <= t < b for a, b in spans) and (last_b is None or t - last_b >= 0.3):
                state.update_baseline()
                last_b = t
        sock.settimeout(0.05)
        # ---- rollbacks at the end of episodes
        for item in [r for r in rollbacks if now >= r[0]]:
            rollbacks.remove(item)
            if args.dry_run:
                continue
            t_sent = time.time()
            try:
                adapter.rollback(0)
                ok = True
            except Exception as exc:          # noqa: BLE001
                ok = False
                log(dict(event="rollback_error", id=item[1], error=str(exc)))
            log(dict(event="rollback", id=item[1], t_sent=t_sent, t_ack=time.time(), ok=ok))
        # ---- responses
        for item in [p for p in pending if now >= p[0]]:
            pending.remove(item)
            ep = item[1]
            if ep["id"] not in active or not state.ready():
                log(dict(event="skipped", id=ep["id"], reason="episode over" if ep["id"] not in active else "twin not ready"))
                continue
            method = methods[(n_resp + offset) % len(methods)]
            n_resp += 1
            cls = ep["class"]
            p = ep.get("params") or {}
            victim = ep.get("victim") or p.get("server")
            risks = {c: (RISK_CLASS if c == cls else RISK_OTHER) for c in CLASSES[1:]}
            t_ctx = state.t
            ctx, aggs = state.context(risks, cls, victim, tick=int(round(t_ctx * 10)))
            rules, synth_ms, note = choose(method, ctx, cfg.response, seed=int(ep["id"]))
            t_sent = t_ack = None
            version, error = None, None
            if rules and not args.dry_run:
                version = adapter.current_version + 1
                t_sent = time.time()
                try:
                    adapter.install(rules, version)
                except Exception as exc:      # noqa: BLE001
                    error = str(exc)
                t_ack = time.time()
            pred = predict(ctx, rules, cfg.response)
            # ground truth of the episode, for scoring only (the choice above did not see it)
            label_aggregates(aggs, ep)
            for f, a in zip(ctx.flows, aggs):
                f.is_attack, f.attack_class = a["is_attack"], a["attack_class"]
            gt = evaluate_ground_truth(rules, ctx, cfg.response, synthesis_ms=synth_ms)
            gt_none = evaluate_ground_truth([], ctx, cfg.response)
            log(dict(event="response", id=ep["id"], cls=cls, kind=p.get("kind"), method=method, note=note,
                     victim=victim, attackers=ep.get("attacker"), t_start=ep["t"], t_context=t_ctx,
                     synthesis_ms=synth_ms, t_install_sent=t_sent, t_install_ack=t_ack, version=version, error=error,
                     rules=[rule_to_json(r) for r in rules], prediction=pred, ground_truth=gt,
                     ground_truth_none=gt_none,
                     context=dict(base_latency_ms=ctx.base_latency_ms, legit_demand_mbps=ctx.legit_demand_bps / 1e6,
                                  fill={s: [st.tcam_used, st.tcam_capacity] for s, st in ctx.switches.items()},
                                  unauthorised=[dict(switch=r.switch, match=r.match, priority=r.priority, note=r.note)
                                                for r in ctx.installed_rules if not r.authorised],
                                  aggregates=[dict(key=list(map(str, a["key"])), pps=a["pkt_rate"], bps=8 * a["byte_rate"],
                                                   s=a["suspicion"], attack=a["is_attack"], flows=a["flows"],
                                                   residual=a["residual"], pseudo=a["pseudo"],
                                                   via=None if a["via"] is None else hex(a["via"]))
                                              for a in aggs])))
        if run_ended and not pending and not rollbacks:
            break
    log(dict(event="responder_end", t=time.time(), responses=n_resp))
    out.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
