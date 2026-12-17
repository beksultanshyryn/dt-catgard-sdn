"""What the twin state of the response module sees at the response contexts of a recorded live series
(stand/scripts/responder.py, runs/stand/v2r): a check of the context construction against the episodes'
ground truth, without installing anything.

For every response (responses.jsonl, event "response") the run's raw snapshots are fed to StandTwinState up
to the response's t_context (baseline learned on the ticks outside episodes, as the responder did) and the
ResponseContext is built as the responder built it (class and victim of the episode, risk 0.55 / 0.02).
Reported per context:

  * control-plane flood: whether the attacker's port has a table-miss (residual) aggregate, its rate against
    the port's rate, the explained part and the table-1 table-miss counter rate of the switch (M_sw), and
    whether the candidates hold per-port (in_port) table-miss rules for the attacker;
  * flow-table saturation: the suspects of the context against the attackers, the new-entry rate and the
    fan-out of the attacker and of the most active other host;
  * policy violation, acl_tamper with a restore installed: the residual aggregates at the attacker's port
    after the restore (a phantom residual would be the attacker's packets dropped by the restored ACL);
  * the level-2 selection on the context: the knee of NSGA-II (seed = episode id, as the responder), its
    predicted residual risk against the risk of the empty policy R0 and the twin's resolution delta_R, and
    the outcome of the selection guard (knee / template fallback / no admissible policy).

    python stand/scripts/response_context_check.py runs/stand/v2r [--out /tmp/check.json] [--jobs 8]
"""
from __future__ import annotations

import argparse
import collections
import glob
import gzip
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
if os.path.join(REPO, "src") not in sys.path:
    sys.path.insert(0, os.path.join(REPO, "src"))

from dt_catgard.config import load_config  # noqa: E402
from dt_catgard.data.build import make_topology  # noqa: E402
from dt_catgard.experiments.response_stand import episodes_of, inventory_for  # noqa: E402
from dt_catgard.response import PolicyEvaluator, generate_candidates, run_nsga2, select_template  # noqa: E402
from dt_catgard.response.rules import PRIO_MISS_METER  # noqa: E402
from dt_catgard.response.stand_context import StandTwinState  # noqa: E402
from dt_catgard.schema import CLASSES  # noqa: E402

RISK_CLASS, RISK_OTHER = 0.55, 0.02
QUIET_AFTER_S = 12.0
AFTER_FROM_S = 2.0       # acl_tamper: residuals sampled from this long after the REST call ...
AFTER_EVERY_S = 0.5      # ... every this often, until the end of the episode
NEW_RATE_MIN = 20.0      # new-entry rate (pairs) that counts for the fan-out


def table_miss_rate(state, sw):
    """Packets/s of the table-1 table-miss rule of switch sw (None if the rule is not seen)."""
    for r, pr, _, _ in state._rule_rates(sw):
        if int(r[9]) == 1 and int(r[1]) == 0 and list(r[10] or []) == ["output:controller"]:
            return float(pr)
    return None


def new_entry_pairs(state, topo):
    """(src host, dst host) -> new reactive entries per second at the source's ingress switch over the
    rate window (the discriminator of flow-table saturation: the attacker fans out, a victim replies)."""
    pairs = collections.Counter()
    for sw in topo.switches:
        t0, t1 = state._window(sw)
        span = max((t1 or 0.0) - (t0 or 0.0), 0.1)
        for r, _, _, new in state._rule_rates(sw):
            m = r[0] or {}
            if new and int(r[9]) == 1 and int(r[1]) == 10:
                src, dst = state.ip2host.get(m.get("ipv4_src")), state.ip2host.get(m.get("ipv4_dst"))
                if src and dst and state.hosts[src]["switch"] == sw:
                    pairs[(src, dst)] += 1.0 / span
    return pairs


def fan_out(pairs):
    fan = collections.defaultdict(set)
    for (s, d), v in pairs.items():
        if v >= NEW_RATE_MIN:
            fan[s].add(d)
    return {s: len(d) for s, d in fan.items()}


def residual_at(state, aggs, host):
    """(residual rate at the host's port, port rx, explained, M_sw of its switch)."""
    sw, port = state.hosts[host]["switch"], int(state.hosts[host]["port"])
    t0, t1 = state._window(sw)
    pr = state._port_rates(sw, t0, t1).get(port)
    rx = None if pr is None else float(pr[0])
    hp = state.handled().get(host, (0.0, 0.0))[0]
    explained = hp + sum(a["pkt_rate"] for a in aggs if a["phys"] == host and not a["residual"]
                         and (not a["pseudo"] or a.get("phys_known", True)))
    res = [a for a in aggs if a["residual"] and a["phys"] == host]
    return (sum(a["pkt_rate"] for a in res) if res else None), rx, explained, table_miss_rate(state, sw)


def selection(ctx, cfg, seed):
    """The level-2 selection on a context, with the guard emulated so that old and new code are compared
    alike: knee (2.17), R0, delta_R, admissibility of the knee and of the template."""
    cands = generate_candidates(ctx)
    out = dict(n_candidates=len(cands))
    if not cands:
        out.update(note="no candidates")
        return out
    ev = PolicyEvaluator(ctx, cands, cfg, seed=seed)
    r0 = float(ev.evaluate(np.zeros((1, ev.m), dtype=bool), replay=False).F[0, 0])
    delta = float(ev.resolution()[0])
    res = run_nsga2(ev, cfg, seed=seed)
    out.update(r0=r0, delta=delta, n_front=int(len(res.pareto_idx)),
               code_note=getattr(res, "note", None), code_knee=res.knee is not None)
    front = ev.evaluate(res.X[res.pareto_idx], replay=False) if len(res.pareto_idx) else None
    out["n_admissible"] = int((front.F[:, 0] < r0 - delta).sum()) if front is not None else 0
    out["front_min_f1_pct"] = None if front is None else float(100.0 * front.F[:, 0].min() / max(r0, 1e-12))
    knee_f1 = None if res.knee is None else float(res.evaluation.F[res.knee, 0])
    out["knee_f1_pct"] = None if knee_f1 is None else float(100.0 * knee_f1 / max(r0, 1e-12))
    out["knee_rules"] = None if res.knee is None else int(ev.active_mask(res.X[res.knee]).sum())
    if knee_f1 is not None and r0 - knee_f1 > delta:
        out["note"] = "knee"
        return out
    tpl = select_template(ctx, cfg)
    out["template_verified"] = bool(tpl.verified)
    if tpl.verified and tpl.rules:
        tv = PolicyEvaluator(ctx, tpl.rules, cfg, seed=seed)
        f1 = float(tv.evaluate(np.ones((1, tv.m), dtype=bool), replay=False).F[0, 0])
        out["template_f1_pct"] = float(100.0 * f1 / max(r0, 1e-12))
        if r0 - f1 > delta:
            out["note"] = "template fallback"
            return out
    out["note"] = "no admissible policy"
    return out


def check_run(args):
    run_dir, cfg_path = args
    cfg = load_config(cfg_path)
    resp_path, raw = os.path.join(run_dir, "responses.jsonl"), os.path.join(run_dir, "snapshots.jsonl.gz")
    if not (os.path.exists(resp_path) and os.path.exists(raw)):
        return []
    responses = [json.loads(l) for l in open(resp_path, encoding="utf-8") if l.strip()]
    responses = sorted((r for r in responses if r.get("event") == "response"), key=lambda r: r["t_context"])
    events = [json.loads(l) for l in open(os.path.join(run_dir, "scenario.jsonl"), encoding="utf-8") if l.strip()]
    start = next(e for e in events if e["event"] == "run_start")
    topo_name = start.get("topology") or "fig3_1"
    topo = make_topology(topo_name)
    inv = inventory_for(topo_name, int(start.get("tcam_capacity") or cfg.data.generator.tcam_capacity))
    eps = {e["id"]: e for e in episodes_of(events)}
    spans = [(e["t"] - 1.0, e["t_end"] + QUIET_AFTER_S) for e in eps.values()]
    state = StandTwinState(inv, topo)
    rows, i, last_b = [], 0, None
    after = []        # acl_tamper responses with a restore installed: (next sample time, row)
    with gzip.open(raw, "rt", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            d = json.loads(line)
            state.feed(d.get("snapshot", d))
            t = state.t
            if not state.ready():
                continue
            if not any(a <= t < b for a, b in spans) and (last_b is None or t - last_b >= 0.3):
                state.update_baseline()
                last_b = t
            for item in after:
                t_next, row, ep = item
                if t < t_next or t > ep["t_end"]:
                    continue
                item[0] = t + AFTER_EVERY_S
                aggs, rules = state.snapshot_aggregates()
                for att in ep.get("attacker") or []:
                    res, rx, expl, m = residual_at(state, aggs, att)
                    row["after"].append(dict(t=t - row["t_ref"], residual=res, rx=rx, explained=expl, miss=m,
                                             unauthorised=int(sum(1 for q in rules if not q["authorised"]))))
            while i < len(responses) and t >= responses[i]["t_context"]:
                r = responses[i]
                i += 1
                ep = eps.get(r["id"])
                if ep is None:
                    continue
                cls, p = ep["class"], ep.get("params") or {}
                victim = ep.get("victim") or p.get("server")
                atts = list(ep.get("attacker") or [])
                risks = {c: (RISK_CLASS if c == cls else RISK_OTHER) for c in CLASSES[1:]}
                ctx, aggs = state.context(risks, cls, victim, tick=int(round(t * 10)), episode=ep)
                row = dict(run=os.path.basename(run_dir), id=r["id"], cls=cls, kind=p.get("kind"), method=r["method"],
                           live_note=r.get("note"), attackers=atts, victim=victim, suspects=list(ctx.suspects),
                           t_ref=r.get("t_install_sent") or r["t_context"], after=[])
                if cls == "ControlPlaneFlood":
                    cands = generate_candidates(ctx)
                    per = []
                    for att in atts:
                        res, rx, expl, m = residual_at(state, aggs, att)
                        sw = state.hosts[att]["switch"]
                        port_c = [c for c in cands if c.switch == sw and c.match == {"in_port": att}
                                  and c.priority <= PRIO_MISS_METER]
                        per.append(dict(host=att, residual=res, rx=rx, explained=expl, miss=m,
                                        in_port_candidates=[(c.action, c.priority, c.rate_limit_pps) for c in port_c],
                                        suspect=att in ctx.suspects))
                    row["attackers_info"] = per
                    row["other_residuals"] = [(a["phys"], round(a["pkt_rate"], 1)) for a in aggs
                                              if a["residual"] and a["phys"] not in atts]
                elif cls == "FlowTableSaturation":
                    pairs = new_entry_pairs(state, topo)
                    fan = fan_out(pairs)
                    per = []
                    for att in atts:
                        mine = [a for a in aggs if a["phys"] == att and not a["residual"] and not a["pseudo"]]
                        per.append(dict(host=att, suspect=att in ctx.suspects, fan_out=fan.get(att, 0),
                                        new_rate=float(sum(v for (s, _), v in pairs.items() if s == att)),
                                        aggs=[dict(dst=a["dst"], flows=a["flows"], new_flows=a.get("new_flows"),
                                                   new_rate=a.get("new_rate"), novelty=round(state.novelty(a), 3),
                                                   suspicion=round(a["suspicion"], 3), attack=a["is_attack"])
                                              for a in sorted(mine, key=lambda a: -a["flows"])[:5]]))
                    row["attackers_info"] = per
                    others = {s: v for s, v in fan.items() if s not in atts}
                    row["other_fan_out"] = dict(sorted(others.items(), key=lambda kv: -kv[1])[:3])
                    row["other_max_new_rate"] = float(max([v for (s, _), v in pairs.items() if s not in atts] + [0.0]))
                    row["residual_hosts"] = [a["phys"] for a in aggs if a["residual"]]
                if cls in ("ControlPlaneFlood", "FlowTableSaturation"):
                    row["selection"] = selection(ctx, cfg.response, seed=int(ep["id"]))
                if p.get("kind") == "acl_tamper" and r.get("version") and not r.get("error") and \
                        any(x["action"] == "restore_policy" for x in r.get("rules") or []):
                    after.append([row["t_ref"] + AFTER_FROM_S, row, ep])
                rows.append(row)
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--config", default=os.path.join(REPO, "configs", "stand_offline.yaml"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 2))
    args = ap.parse_args(argv)
    runs = []
    for p in args.paths:
        if os.path.exists(os.path.join(p, "scenario.jsonl")):
            runs.append(p)
        else:
            runs += sorted(os.path.dirname(x) for x in glob.glob(os.path.join(p, "*", "responses.jsonl")))
    work = [(r, args.config) for r in runs]
    if args.jobs > 1 and len(runs) > 1:
        from multiprocessing import Pool
        with Pool(min(args.jobs, len(runs))) as pool:
            rows = [r for part in pool.map(check_run, work) for r in part]
    else:
        rows = [r for w in work for r in check_run(w)]
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(rows, fh, indent=1, default=str)
    print(summary(rows))
    return 0


def summary(rows) -> str:
    L = []
    cpf = [r for r in rows if r["cls"] == "ControlPlaneFlood"]
    L.append(f"control-plane flood contexts: {len(cpf)}")
    for r in cpf:
        for a in r["attackers_info"]:
            L.append(f"  {r['run']} ep{r['id']} {r['kind']:<11} {a['host']}: residual "
                     f"{'-' if a['residual'] is None else round(a['residual'])} rx {round(a['rx'] or 0)} "
                     f"explained {round(a['explained'])} miss {'-' if a['miss'] is None else round(a['miss'])} "
                     f"suspect {a['suspect']} in_port cands {len(a['in_port_candidates'])} "
                     f"others {r['other_residuals']} sel {r['selection'].get('note')}")
    n_res = sum(1 for r in cpf for a in r["attackers_info"] if a["residual"] is not None)
    n_cand = sum(1 for r in cpf for a in r["attackers_info"] if a["in_port_candidates"])
    n_att = sum(len(r["attackers_info"]) for r in cpf)
    L.append(f"  attacker ports with a residual aggregate: {n_res}/{n_att}; with in_port candidates: {n_cand}/{n_att}; "
             f"phantom residuals at other hosts: {sum(len(r['other_residuals']) for r in cpf)}")
    fts = [r for r in rows if r["cls"] == "FlowTableSaturation"]
    L.append(f"flow-table saturation contexts: {len(fts)}")
    for r in fts:
        a = r["attackers_info"][0]
        L.append(f"  {r['run']} ep{r['id']} {r['kind']:<10} {a['host']}: suspects {r['suspects']} fan_out {a['fan_out']} "
                 f"new_rate {round(a['new_rate'])} others {r['other_fan_out']} other_max_new {round(r['other_max_new_rate'])} "
                 f"aggs {[(x['dst'], x['flows'], x['new_flows'], x['novelty'], x['suspicion']) for x in a['aggs'][:3]]} "
                 f"sel {r['selection'].get('note')}")
    exact = sum(1 for r in fts if set(r["suspects"]) == set(r["attackers"]))
    incl = sum(1 for r in fts if set(r["attackers"]) <= set(r["suspects"]))
    L.append(f"  suspects == attackers: {exact}/{len(fts)}; attackers among the suspects: {incl}/{len(fts)}; "
             f"suspects that are not attackers: {sum(len(set(r['suspects']) - set(r['attackers'])) for r in fts)}")
    sel = collections.Counter((r["cls"], r["selection"].get("note")) for r in rows if "selection" in r)
    L.append("selection guard: " + ", ".join(f"{c} {n}: {v}" for (c, n), v in sorted(sel.items())))
    code = collections.Counter((r["cls"], r["selection"].get("code_note")) for r in rows if "selection" in r)
    L.append("  run_nsga2 note: " + ", ".join(f"{c} {n}: {v}" for (c, n), v in sorted(code.items())))
    tam = [r for r in rows if r["kind"] == "acl_tamper" and r["after"]]
    L.append(f"acl_tamper responses with a restore installed: {len(tam)}")
    for r in tam:
        res = [x["residual"] for x in r["after"] if x["residual"] is not None]
        L.append(f"  {r['run']} ep{r['id']} {r['method']}: samples {len(r['after'])}, with a residual at the attacker "
                 f"{len(res)}, max {round(max(res)) if res else 0} pps, rx {round(np.mean([x['rx'] for x in r['after']]))} "
                 f"explained {round(np.mean([x['explained'] for x in r['after']]))} miss "
                 f"{round(np.mean([x['miss'] for x in r['after'] if x['miss'] is not None] or [0]))} "
                 f"unauthorised after {[x['unauthorised'] for x in r['after']][:6]}")
    return "\n".join(L)


if __name__ == "__main__":
    sys.exit(main())
