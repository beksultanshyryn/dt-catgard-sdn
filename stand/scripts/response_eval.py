"""Twin prediction against the measured network after a policy is installed (runs with the responder,
stand/scripts/responder.py; reviewer questions 3.5, 3.9 / 10.7, 3.10).

For every response of responses.jsonl of the runs, the run's raw snapshots (snapshots.jsonl.gz) are fed
through the same twin state the responder used (StandTwinState). Measured are, on the context (the
moment the policy was chosen) and AFTER the policy (from SETTLE_S to SETTLE_S + WINDOW_S after the
REST call; for the control episodes without response the same offsets):

  * attack traffic: packets/s of the aggregates that are the episode's attack (ground truth of the
    scenario log, StandTwinState.label_aggregates) -- measured mitigation = 1 - after / before;
  * legitimate throughput: Mbit/s of the other aggregates;
  * TCAM fill: largest table fill of a switch (table statistics); link loads (port counters);
  * latency of legitimate traffic: mean over the legitimate aggregates of the sum of the measured one-way
    delays of the links of their path (delay probes of the Ryu app);
  * timing: synthesis (responder), REST call, the first snapshot that shows the new policy version,
    the first moment from which the class's primary quantity (primary(): traffic delivered to the victim,
    Packet-In of the attackers' switches, traffic of unapproved rules; over FAST_S where the counters are read
    every tick, fast_primary()), counted above its level before the attack, stays for HOLD_S below half of its
    value when the policy was chosen, and below a tenth of it (recovery);
  * legitimate throughput before the attack (PRE_S before the episode's start): the reference of the
    throughput lost to the attack and the response (D_thr of the resilience index (2.22));
  * collateral_pps: the part of the attack-labelled traffic at the context that already existed before the
    episode -- the rates of the attack-labelled aggregates (by key) over the same PRE_S window: traffic
    the labels of the episode ascribe to the attack but that the attacker exchanged with the victim before
    it (e.g. background connections of the attacker with the server of a policy violation); a response
    that removes the attack leaves it, so the measured mitigation of the labelled traffic stays below 100 %.

Prediction errors: the twin's prediction (and the prediction with the ground truth) of mitigation,
legitimate throughput, TCAM fill and link loads against the measurement after; differences of the
control episodes (no response) show what changes without a policy.

    python stand/scripts/response_eval.py runs/stand/v2r [--out results/response_eval_v2r.md]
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

from dt_catgard.data.build import make_topology  # noqa: E402
from dt_catgard.experiments.response_stand import episodes_of, inventory_for  # noqa: E402
from dt_catgard.response.stand_context import StandTwinState, label_aggregates  # noqa: E402

SETTLE_S = 2.5        # control episodes (no policy): measured from the REST-call time + this
WINDOW_S = 3.0        # length of the AFTER window
IDLE_S = 12.0         # steady-state table fill: idle timeout of reactive rules (10 s) + margin
EFFECT_SHARE = 0.5
FAST_S = 0.3          # window of the timing quantities where the counters allow it (ports, Packet-In: every tick)
HOLD_S = 1.0          # the timing quantity must stay below the share this long (a pulsed attack has short gaps)
RECOVERY_SHARE = 0.1  # recovery: attack traffic at most a tenth of its context value
PRE_S = (3.5, 0.5)    # legitimate throughput before the attack: from 3.5 to 0.5 s before the episode's start


def measure(state, ep):
    """Measured quantities of the current state for episode ep: attack traffic forwarded by reactive rules
    (it reaches its destination), attack traffic that misses the tables at the attackers' ports and is not
    handled by a rule (it goes to the controller or is dropped by the Packet-In limit), traffic of
    unapproved rules, Packet-In per second of the attackers' switches."""
    aggs, rules = state.snapshot_aggregates()
    label_aggregates(aggs, ep)
    att = sum(a["pkt_rate"] for a in aggs if a["is_attack"])
    fwd = sum(a["pkt_rate"] for a in aggs if a["is_attack"] and not a["residual"] and not a["pseudo"])
    miss = sum(a["pkt_rate"] for a in aggs if a["is_attack"] and a["residual"])
    pv = sum(a["pkt_rate"] for a in aggs if a["is_attack"] and (a["pseudo"] or a["via"] is not None))
    # packets/s delivered to the victim (port counters of its switch port: they see what meters and drops
    # let through, which rule counters do not -- Open vSwitch credits a rule with every packet of the
    # datapath flow, also those a meter then drops) and the legitimate part of it (rule counters)
    victim = (ep or {}).get("victim") or ((ep or {}).get("params") or {}).get("server")
    to_victim = legit_to_victim = None
    if victim in state.hosts:
        vs, vp = state.hosts[victim]["switch"], int(state.hosts[victim]["port"])
        pr = state._port_rates(vs).get(vp)
        if pr is not None:
            to_victim = pr[2]
            legit_to_victim = sum(a["pkt_rate"] for a in aggs if not a["is_attack"] and a["dst"] == victim
                                  and not a["pseudo"])
    sws = sorted({state.hosts[h]["switch"] for h in (ep.get("attacker") or []) if h in state.hosts}) if ep else []
    pins = [state.packet_in_rate(s) for s in sws]
    pin = sum(x for x in pins if x is not None) if pins and any(x is not None for x in pins) else None
    legit = [a for a in aggs if not a["is_attack"] and not a["pseudo"] and a["dst"] is not None]
    legit_mbps = sum(8.0 * a["byte_rate"] for a in legit) / 1e6
    lat, w = 0.0, 0.0
    for a in legit:
        path = state._path(a)
        d = [state.delays.get((x, y)) for x, y in zip(path[:-1], path[1:])]
        if d and all(v is not None for v in d) and a["byte_rate"] > 0:
            lat += sum(d) * a["byte_rate"]
            w += a["byte_rate"]
    fill = {s: (u / c if c else 0.0) for s, (u, c) in state.fill.items()}
    delivered = None if to_victim is None else max(0.0, to_victim - legit_to_victim)
    return dict(attack_pps=att, fwd_attack_pps=fwd, miss_attack_pps=miss, pv_attack_pps=pv, packet_in=pin,
                delivered_attack_pps=delivered, legit_to_victim_pps=legit_to_victim,
                legit_mbps=legit_mbps, latency_ms=(lat / w) if w > 0 else None,
                tcam_fill=max(fill.values()) if fill else None, fill=fill,
                links={f"{u}>{v}": x / 1e6 for (u, v), x in state.link_loads().items()},
                unauthorised=sum(1 for r in rules if not r["authorised"]), version=state.policy_version,
                rates={a["key"]: a["pkt_rate"] for a in aggs}, attack_keys=[a["key"] for a in aggs if a["is_attack"]])


def collateral(before, pre_rates):
    """Packets/s of the aggregates labelled as the attack at the context (``before``) that already existed
    before the episode: their rates (by key) in the samples of the PRE_S window, mean over the samples;
    None without samples."""
    if not pre_rates:
        return None
    keys = before.get("attack_keys") or []
    return float(np.mean([sum(r.get(k, 0.0) for k in keys) for r in pre_rates]))


def primary(m, cls):
    """The measured quantity a response of class cls is meant to bring down: DDoS -- attack traffic delivered to
    the victim (its port counters: meters act there, rule counters do not show them); flow-table saturation and
    control-plane flood -- Packet-In of the attackers' switches; policy violation -- traffic of unapproved rules.
    Falls back to all attack traffic (forwarded, missing the tables, through unapproved rules) if the quantity is
    not measured."""
    if cls == "DDoS":
        v = m.get("delivered_attack_pps")
    elif cls in ("FlowTableSaturation", "ControlPlaneFlood"):
        v = m.get("packet_in")
    else:
        v = m.get("pv_attack_pps")
    if v is None:
        v = m["fwd_attack_pps"] + m["miss_attack_pps"] + m["pv_attack_pps"]
    return float(v)


def _rate_since(q, t_from):
    """Rate of a cumulative counter deque [(t, value)] from the sample nearest t_from to the newest."""
    if not q or len(q) < 2:
        return None
    a = min(q, key=lambda it: abs(it[0] - t_from))
    b = q[-1]
    if b[0] - a[0] < 0.05:
        return None
    return max(0.0, (b[1] - a[1]) / (b[0] - a[0]))


def fast_primary(state, ep, cls, m):
    """primary() over the last FAST_S instead of the rate window where the counters allow it -- the victim's
    port counters (DDoS) and the Packet-In counters (flow-table saturation, control-plane flood) are read every
    tick; traffic of unapproved rules comes from rule counters, which Open vSwitch updates in steps of about
    0.5 s, and keeps the rate window. For the timing of the effect: over the rate window a step change shows
    only after up to rate_window_s."""
    t = state.t
    if cls == "DDoS":
        victim = (ep or {}).get("victim") or ((ep or {}).get("params") or {}).get("server")
        if victim in state.hosts and m.get("legit_to_victim_pps") is not None:
            vs, vp = state.hosts[victim]["switch"], int(state.hosts[victim]["port"])
            pr = state._port_rates(vs, t - FAST_S, t).get(vp)
            if pr is not None:
                return max(0.0, pr[2] - m["legit_to_victim_pps"])
    elif cls in ("FlowTableSaturation", "ControlPlaneFlood"):
        sws = sorted({state.hosts[h]["switch"] for h in ((ep or {}).get("attacker") or []) if h in state.hosts})
        rates = [_rate_since(state.pin.get(s), t - FAST_S) for s in sws]
        if rates and all(x is not None for x in rates):
            return float(sum(rates))
    return primary(m, cls)


def _policy_version(cookie):
    from dt_catgard.collector.snapshot import KIND_POLICY, cookie_kind
    return (int(cookie) >> 16) & 0xFFFFFF if cookie_kind(cookie) == KIND_POLICY else None


def rules_in_tables(state, version, switches):
    """The newest flow table of every switch in `switches` holds a rule of policy `version`."""
    for sw in switches:
        q = state.tables.get(sw)
        if not q or not any(_policy_version(r[2]) == version for r in q[-1][1]):
            return False
    return True


def evaluate_run(run_dir):
    """Rows of every response of one run. Timeline of a response: the context (when the policy was chosen);
    the REST call; the moment the twin sees the policy's rules in the flow tables of every switch they were
    installed on ("visible"; the Ryu app polls the flow table of a switch every few ticks, and under a flood
    the replies come later); AFTER = from rate_window_s after "visible" (rates over the window then contain
    only the new rules' effect) for WINDOW_S; STEADY = the table fill IDLE_S after the call (removed
    micro-flows expire with the idle timeout), if the episode lasts that long. Control episodes without a
    policy use the REST-call time + SETTLE_S."""
    resp_path = os.path.join(run_dir, "responses.jsonl")
    raw = os.path.join(run_dir, "snapshots.jsonl.gz")
    if not (os.path.exists(resp_path) and os.path.exists(raw)):
        return []
    responses = [json.loads(l) for l in open(resp_path, encoding="utf-8") if l.strip()]
    responses = [r for r in responses if r.get("event") == "response"]
    if not responses:
        return []
    events = [json.loads(l) for l in open(os.path.join(run_dir, "scenario.jsonl"), encoding="utf-8") if l.strip()]
    start = next(e for e in events if e["event"] == "run_start")
    topo_name = start.get("topology") or "fig3_1"
    topo = make_topology(topo_name)
    inv = inventory_for(topo_name, int(start.get("tcam_capacity") or 20000))
    eps = {e["id"]: e for e in episodes_of(events)}
    spans = [(e["t"] - 1.0, e["t_end"] + 12.0) for e in eps.values()]
    state = StandTwinState(inv, topo)
    win = state.rate_window_s
    st = []
    for r in responses:
        t_ref = r.get("t_install_sent") or r["t_context"]
        installed = bool(r.get("rules")) and r.get("version") and not r.get("error")
        targets = sorted({x["switch"] for x in r.get("rules") or [] if x["action"] != "restore_policy"})
        t_start = eps.get(r["id"], {}).get("t", r["t_context"])
        st.append(dict(t_ref=t_ref, installed=installed, targets=targets, t_vis=None if installed else t_ref,
                       before=None, after=[], steady=None, effect=None, recovery=None, version_seen=None, pre=[],
                       pre_rates=[], t_start=t_start, t_end=eps.get(r["id"], {}).get("t_end", t_ref + 60.0)))
    last_b = None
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
            for r, x in zip(responses, st):
                if t < x["t_start"] - PRE_S[0] or t > x["t_ref"] + 20.0:
                    continue
                ep = eps.get(r["id"])
                if t <= x["t_start"] - PRE_S[1]:
                    if not x["pre"] or t - x["pre"][-1][0] >= 0.5:
                        mp = measure(state, ep)
                        x["pre"].append((t, mp["legit_mbps"], fast_primary(state, ep, r["cls"], mp)))
                        x["pre_rates"].append(mp["rates"])
                    continue
                if t < r["t_context"] - 1.0:
                    continue
                if x["before"] is None and t >= r["t_context"]:
                    x["before"] = measure(state, ep)
                if t < x["t_ref"]:
                    continue
                if x["installed"] and x["version_seen"] is None and r.get("version") and \
                        state.policy_version >= int(r["version"]):
                    x["version_seen"] = t - x["t_ref"]
                if (x["effect"] is None or x["recovery"] is None) and x["installed"] and \
                        x["before"] is not None and t < x["t_end"]:
                    # the class's quantity above its level before the attack, over FAST_S, against its value
                    # over the rate window when the policy was chosen; it has to stay below for HOLD_S
                    base = float(np.mean([p for _, _, p in x["pre"]])) if x["pre"] else 0.0
                    b0 = primary(x["before"], r["cls"]) - base
                    left = fast_primary(state, ep, r["cls"], measure(state, ep)) - base
                    for key, share in (("effect", EFFECT_SHARE), ("recovery", RECOVERY_SHARE)):
                        if x[key] is not None:
                            continue
                        if b0 > 0 and left <= share * b0:
                            x.setdefault(key + "_since", t)
                            if t - x[key + "_since"] >= HOLD_S:
                                x[key] = x[key + "_since"] - x["t_ref"]
                        else:
                            x.pop(key + "_since", None)
                if x["t_vis"] is None and x["installed"]:
                    if not x["targets"] or rules_in_tables(state, int(r["version"]), x["targets"]):
                        x["t_vis"] = t
                if x["t_vis"] is None:
                    continue
                t0 = x["t_vis"] + (win if x["installed"] else SETTLE_S)
                if t0 <= t <= t0 + WINDOW_S and t < x["t_end"] and \
                        (not x["after"] or t - x["after"][-1][0] >= 0.5):
                    x["after"].append((t, measure(state, ep)))
                if x["steady"] is None and t >= x["t_ref"] + IDLE_S and t < x["t_end"]:
                    x["steady"] = measure(state, ep)
    out = []
    for i, (r, x) in enumerate(zip(responses, st)):
        b = x["before"]
        a = [m for _, m in x["after"]]
        if b is None or not a:
            continue

        def mean(key):
            v = [m[key] for m in a if m.get(key) is not None]
            return float(np.mean(v)) if v else None
        links = collections.defaultdict(list)
        for m in a:
            for kk, v in m["links"].items():
                links[kk].append(v)
        after_links = {kk: float(np.mean(v)) for kk, v in links.items()}
        pred = r["prediction"]
        ctx_aggs = r["context"]["aggregates"]
        rem = pred.get("removed") or [0.0] * len(ctx_aggs)

        def pred_left(sel):
            return float(sum(z["pps"] * (1.0 - rm) for z, rm in zip(ctx_aggs, rem) if z["attack"] and sel(z)))
        victim = r.get("victim")
        p_deliv = float(sum(z["pps"] * (1.0 - rm) for z, rm in zip(ctx_aggs, rem) if z["attack"] and not z["residual"]
                            and not z["pseudo"] and z["key"][2] == victim))
        p_fwd = pred_left(lambda z: not z["residual"] and not z["pseudo"] and z["via"] is None)
        p_miss = pred_left(lambda z: z["residual"])
        p_pv = pred_left(lambda z: z["pseudo"] or z["via"] is not None)
        errs = [abs(pred["link_mbps"][kk] - after_links[kk]) for kk in pred.get("link_mbps", {}) if kk in after_links]
        rel = [abs(pred["link_mbps"][kk] - after_links[kk]) / max(after_links[kk], 1.0)
               for kk in pred.get("link_mbps", {}) if kk in after_links and after_links[kk] >= 1.0]
        # primary measured effect by class: DDoS -- attack traffic delivered to the victim (port counters);
        # flow-table saturation and control-plane flood -- Packet-In of the attackers' switches (every new
        # micro-flow and every table miss is one); policy violation -- traffic of the unapproved rules
        cls = r["cls"]
        b_pin, a_pin = b["packet_in"], mean("packet_in")
        if cls == "DDoS":
            prim_b, prim_a = b.get("delivered_attack_pps"), mean("delivered_attack_pps")
            prim_p = p_deliv
            prim_b_model = float(sum(z["pps"] for z in ctx_aggs if z["attack"] and not z["residual"]
                                     and not z["pseudo"] and z["key"][2] == victim))
        elif cls in ("FlowTableSaturation", "ControlPlaneFlood"):
            prim_b, prim_a = b_pin, a_pin
            att_miss = [(z, rm) for z, rm in zip(ctx_aggs, rem) if z["attack"] and (z["residual"] or z["flows"] > 0)]
            tot = sum(z["pps"] for z, _ in att_miss)
            left = sum(z["pps"] * (1.0 - rm) for z, rm in att_miss)
            prim_b_model = 1.0
            prim_p = None if b_pin is None or tot <= 0 else 1.0 - (left / tot)   # predicted share removed
        else:
            prim_b, prim_a = b["pv_attack_pps"], mean("pv_attack_pps")
            prim_p = p_pv
            prim_b_model = float(sum(z["pps"] for z in ctx_aggs if z["attack"] and (z["pseudo"] or z["via"] is not None)))
        meas_prim = None if not prim_b or prim_a is None else 1.0 - prim_a / prim_b
        if cls in ("FlowTableSaturation", "ControlPlaneFlood"):
            pred_prim = prim_p
        else:
            pred_prim = None if not prim_b_model else 1.0 - (prim_p or 0.0) / prim_b_model
        tot_b = b["fwd_attack_pps"] + b["miss_attack_pps"] + b["pv_attack_pps"]
        tot_a = (mean("fwd_attack_pps") or 0.0) + (mean("miss_attack_pps") or 0.0) + (mean("pv_attack_pps") or 0.0)
        tot_p = p_fwd + p_miss + p_pv
        out.append(dict(run=os.path.basename(run_dir), id=r["id"], cls=r["cls"], kind=r.get("kind"), method=r["method"],
                        n_rules=len(r["rules"]), synthesis_ms=r["synthesis_ms"],
                        install_ms=None if r.get("t_install_ack") is None else 1000.0 * (r["t_install_ack"] - r["t_install_sent"]),
                        version_ms=None if x["version_seen"] is None else 1000.0 * x["version_seen"],
                        visible_ms=None if (x["t_vis"] is None or not x["installed"]) else 1000.0 * (x["t_vis"] - x["t_ref"]),
                        effect_ms=None if x["effect"] is None else 1000.0 * x["effect"],
                        recovery_ms=None if x["recovery"] is None else 1000.0 * x["recovery"],
                        legit_pre_attack=float(np.mean([v for _, v, _ in x["pre"]])) if x["pre"] else None,
                        collateral_pps=collateral(b, x["pre_rates"]),
                        measured_effect=meas_prim, predicted_effect=pred_prim, effect_before=prim_b, effect_after=prim_a,
                        delivered_before=b.get("delivered_attack_pps"), delivered_after=mean("delivered_attack_pps"),
                        predicted_delivered_after=p_deliv,
                        attack_before=tot_b, attack_after=tot_a, predicted_attack_after=tot_p,
                        measured_mitigation=None if tot_b <= 0 else 1.0 - tot_a / tot_b,
                        predicted_mitigation=None if tot_b <= 0 else 1.0 - tot_p / tot_b,
                        predicted_threat_mitigation=pred["mitigation"],
                        fwd_before=b["fwd_attack_pps"], fwd_after=mean("fwd_attack_pps"), predicted_fwd_after=p_fwd,
                        miss_before=b["miss_attack_pps"], miss_after=mean("miss_attack_pps"), predicted_miss_after=p_miss,
                        pv_before=b["pv_attack_pps"], pv_after=mean("pv_attack_pps"), predicted_pv_after=p_pv,
                        packet_in_before=b["packet_in"], packet_in_after=mean("packet_in"),
                        legit_before=b["legit_mbps"], legit_after=mean("legit_mbps"),
                        predicted_legit=pred["legit_mbps"], predicted_legit_gt=1000.0 * r["ground_truth"]["legit_gbps"],
                        tcam_before=b["tcam_fill"], tcam_after=mean("tcam_fill"),
                        tcam_steady=None if x["steady"] is None else x["steady"]["tcam_fill"], predicted_tcam=pred["tcam_fill"],
                        latency_before=b["latency_ms"], latency_after=mean("latency_ms"),
                        predicted_latency=pred["latency_ms"], link_mae_mbps=float(np.mean(errs)) if errs else None,
                        link_rel_err=float(np.median(rel)) if rel else None,
                        unauthorised_before=b["unauthorised"], unauthorised_after=mean("unauthorised")))
    return out


def q(v, digits=1, scale=1.0):
    v = [x * scale for x in v if x is not None and np.isfinite(x)]
    if not v:
        return "—"
    return f"{np.median(v):.{digits}f} [{np.percentile(v, 25):.{digits}f}; {np.percentile(v, 75):.{digits}f}] (n={len(v)})"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--out", default=None)
    ap.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 2))
    args = ap.parse_args(argv)
    runs = []
    for p in args.paths:
        if os.path.exists(os.path.join(p, "scenario.jsonl")):
            runs.append(p)
        else:
            runs += sorted(os.path.dirname(x) for x in glob.glob(os.path.join(p, "*", "responses.jsonl")))
    if args.jobs > 1 and len(runs) > 1:
        from multiprocessing import Pool
        with Pool(min(args.jobs, len(runs))) as pool:
            rows = [r for part in pool.map(evaluate_run, runs) for r in part]
    else:
        rows = [r for run in runs for r in evaluate_run(run)]
    L = ["# Реагирование на стенде: прогноз двойника против измерения после установки политики", "",
         f"Прогоны: {len(runs)}; ответов: {len(rows)}. «После» — {WINDOW_S:g} с, начиная через окно расчёта скоростей "
         "после того, как двойник увидел правила политики в таблицах всех коммутаторов, куда они ставились (контроль без "
         f"ответа — через {SETTLE_S:g} с после момента ответа). Медиана [квартили] (n).", "",
         "## Главный эффект по классу: доля, на которую снизилось (измерено / прогноз двойника), %", "",
         "DDoS — трафик атаки, доставленный жертве (счётчики порта жертвы минус легитимный трафик к ней); переполнение "
         "таблиц и флуд плоскости управления — Packet-In коммутаторов атакующих; нарушение политики — трафик "
         "неутверждённых правил.", "",
         "| Метод | класс | ответов | измерено | прогноз двойника | прогноз − измерение, п.п. |", "|---|---|---|---|---|---|"]
    prim = collections.defaultdict(list)
    for r in rows:
        prim[(r["method"], r["cls"])].append(r)
    for (m, c), rs in sorted(prim.items()):
        d = [100 * (x["predicted_effect"] - x["measured_effect"]) for x in rs
             if x.get("predicted_effect") is not None and x.get("measured_effect") is not None]
        L.append(f"| {m} | {c} | {len(rs)} | {q([x['measured_effect'] for x in rs], 1, 100)} | "
                 f"{q([x['predicted_effect'] for x in rs], 1, 100)} | {q(d, 1)} |")
    L += ["",
         "## Измеренный результат по методам", "",
         "| Метод | класс | ответов | снижение трафика атаки, % (измерено) | (прогноз двойника) | легитимный, Мбит/с до → после | "
         "TCAM, % через 12 с | задержка легитимного, мс до → после | неутверждённых правил до → после | "
         "трафик атаки по разметке, бывший до эпизода, пакетов/с |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    groups = collections.defaultdict(list)
    for r in rows:
        groups[(r["method"], r["cls"])].append(r)
        groups[(r["method"], "все")].append(r)
    for (m, c), rs in sorted(groups.items()):
        L.append(f"| {m} | {c} | {len(rs)} | {q([x['measured_mitigation'] for x in rs], 1, 100)} | "
                 f"{q([x['predicted_mitigation'] for x in rs], 1, 100)} | {q([x['legit_before'] for x in rs])} → "
                 f"{q([x['legit_after'] for x in rs])} | {q([x['tcam_steady'] for x in rs], 2, 100)} | "
                 f"{q([x['latency_before'] for x in rs], 2)} → {q([x['latency_after'] for x in rs], 2)} | "
                 f"{q([x['unauthorised_before'] for x in rs], 0)} → {q([x['unauthorised_after'] for x in rs], 1)} | "
                 f"{q([x.get('collateral_pps') for x in rs], 0)} |")
    L += ["", "«Трафик атаки по разметке, бывший до эпизода» — агрегаты, которые разметка эпизода относит к атаке в "
          "момент ответа, со скоростями, которые они имели за 3,5–0,5 с до начала эпизода (фоновый обмен "
          "атакующего с жертвой): ответ, снявший атаку, его не убирает, и измеренное снижение трафика атаки по "
          "разметке остаётся ниже 100 %."]
    L += ["", "## Трафик атаки, пакетов/с: до → после (прогноз двойника после)", "",
          "| Метод | класс | доходит по правилам | (прогноз) | мимо таблиц в портах атакующих | (прогноз) | "
          "трафик неутверждённых правил | Packet-In коммутаторов атакующих, /с |", "|---|---|---|---|---|---|---|---|"]
    for (m, c), rs in sorted(groups.items()):
        L.append(f"| {m} | {c} | {q([x['fwd_before'] for x in rs], 0)} → {q([x['fwd_after'] for x in rs], 0)} | "
                 f"{q([x['predicted_fwd_after'] for x in rs], 0)} | {q([x['miss_before'] for x in rs], 0)} → "
                 f"{q([x['miss_after'] for x in rs], 0)} | {q([x['predicted_miss_after'] for x in rs], 0)} | "
                 f"{q([x['pv_before'] for x in rs], 0)} → {q([x['pv_after'] for x in rs], 0)} | "
                 f"{q([x['packet_in_before'] for x in rs], 0)} → {q([x['packet_in_after'] for x in rs], 0)} |")
    resp = [r for r in rows if r["method"] != "none"]
    L += ["", "## Точность прогноза двойника (ответы с политикой)", "",
          "| Величина | прогноз − измерение (медиана [квартили]) | |прогноз − измерение| |", "|---|---|---|"]

    def pair(name, pk, mk, scale=1.0, digits=2):
        d = [(x[pk] - x[mk]) for x in resp if x.get(pk) is not None and x.get(mk) is not None]
        L.append(f"| {name} | {q(d, digits, scale)} | {q([abs(v) for v in d], digits, scale)} |")
    pair("снижение трафика атаки, п.п. (прогноз по агрегатам атаки)", "predicted_mitigation", "measured_mitigation", 100, 1)
    pair("легитимный трафик, Мбит/с (двойник)", "predicted_legit", "legit_after")
    pair("легитимный трафик, Мбит/с (с разметкой эпизода)", "predicted_legit_gt", "legit_after")
    pair("заполнение TCAM, п.п. (через 12 с: старые микропотоки истекли)", "predicted_tcam", "tcam_steady", 100)
    pair("трафик атаки, доходящий по правилам, пакетов/с", "predicted_fwd_after", "fwd_after", 1, 0)
    pair("трафик атаки мимо таблиц, пакетов/с", "predicted_miss_after", "miss_after", 1, 0)
    L.append(f"| нагрузка каналов, Мбит/с (средняя абсолютная ошибка по каналам) | {q([x['link_mae_mbps'] for x in resp])} | |")
    L.append(f"| нагрузка каналов, относительная ошибка (медиана по каналам ≥ 1 Мбит/с) | {q([x['link_rel_err'] for x in resp], 2)} | |")
    L += ["", "## Время реакции уровня 2 и уровня 1, мс", "",
          "| Метод | синтез | вызов REST | версия у контроллера | правила в таблицах коммутаторов (видит двойник) | "
          "трафик атаки ниже половины | трафик атаки ≤ 10 % (восстановление) | восстановилось, ответов |",
          "|---|---|---|---|---|---|---|---|"]
    for m in sorted({r["method"] for r in resp}):
        rs = [r for r in resp if r["method"] == m]
        L.append(f"| {m} | {q([x['synthesis_ms'] for x in rs], 0)} | {q([x['install_ms'] for x in rs], 0)} | "
                 f"{q([x['version_ms'] for x in rs], 0)} | {q([x['visible_ms'] for x in rs], 0)} | "
                 f"{q([x['effect_ms'] for x in rs], 0)} | {q([x['recovery_ms'] for x in rs], 0)} | "
                 f"{sum(1 for x in rs if x.get('recovery_ms') is not None)} из {len(rs)} |")
    L += ["", "Время — от вызова REST; «ниже половины» и «восстановление» — главная величина класса (DDoS — трафик атаки, "
          "доставленный жертве; переполнение таблиц и флуд плоскости управления — Packet-In коммутаторов атакующих; "
          "нарушение политики — трафик неутверждённых правил) сверх её уровня до атаки не больше 50 % и 10 % значения в "
          "момент ответа, до конца эпизода.", "",
          "## Легитимный трафик до атаки, в момент ответа и после него, Мбит/с", "",
          "Потеря — 1 − после / до атаки (D_thr индекса (2.22)); «до атаки» — среднее за 3,5–0,5 с до начала эпизода.", "",
          "| Метод | класс | до атаки | в момент ответа | после ответа | потеря относительно трафика до атаки, % |",
          "|---|---|---|---|---|---|"]
    for (m, c), rs in sorted(groups.items()):
        loss = [100.0 * (1.0 - x["legit_after"] / x["legit_pre_attack"]) for x in rs
                if x.get("legit_pre_attack") and x.get("legit_after") is not None]
        L.append(f"| {m} | {c} | {q([x.get('legit_pre_attack') for x in rs])} | {q([x['legit_before'] for x in rs])} | "
                 f"{q([x['legit_after'] for x in rs])} | {q(loss)} |")
    text = "\n".join(L) + "\n"
    print(text)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(text)
        with open(os.path.splitext(args.out)[0] + ".json", "w", encoding="utf-8") as fh:
            json.dump(rows, fh, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
