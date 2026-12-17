"""Check of one recorded testbed run (collector telemetry + scenario log).

`dtcg check-run --telemetry runs/r01/run.jsonl --scenario runs/r01/scenario.jsonl`
answers, before any training, the questions of the trial-run checklist in
stand/README.md:
  1. did the run finish (run_end) or was it discarded, and why;
  2. are there ~10 messages per second, how many ticks the twin lost or quarantined;
  3. which features are missing (NaN share over applicable cells);
  4. are there attack episodes of every class, how many ticks each class got;
  5. does each attack move the features its mechanics should move (median during the
     attack vs median of normal ticks of the same run).
The result is printed as a short report and returned as a dict; problems that make
the run unusable are listed under "errors", doubtful points under "warnings".
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from ..config import Config
from ..schema import (CLASSES, EDGE_FEATURE_NAMES, EDGE_INDEX, NODE_FEATURE_NAMES, NODE_INDEX, EdgeType,
                      Role, edge_applicability, node_applicability)
from ..twin import run_twin
from .build import make_topology
from .stand import labels_from_scenario, read_messages, read_scenario

# Expected effect of each attack (note on the input tensor, table "what deviates"):
# (kind, feature, which elements, direction)
EXPECTED: Dict[str, List[Tuple[str, str, str, int]]] = {
    "DDoS": [("edge", "packet_rate", "data", +1), ("node", "src_entropy", "host", +1),
             ("node", "failed_handshake_share", "host", +1)],
    "FlowTableSaturation": [("node", "tcam_util", "switch", +1), ("node", "flow_mod_rate", "controller", +1),
                            ("node", "rule_age", "switch", -1)],
    "ControlPlaneFlood": [("node", "packet_in_rate", "controller", +1), ("node", "cpu_util", "controller", +1),
                          ("edge", "packet_rate", "control", +1)],
    "PolicyViolation": [("node", "priority_conflicts", "switch", +1), ("node", "version_divergence", "switch", +1)],
}


def _series(arr: np.ndarray, sel: np.ndarray, direction: int) -> np.ndarray:
    """Per-tick extreme over the selected elements in the expected direction (NaN-aware)."""
    x = arr[:, sel]
    with np.errstate(all="ignore"):
        return np.nanmax(x, axis=1) if direction > 0 else np.nanmin(x, axis=1)


def traffic_summary(traffic_dir: str) -> Optional[Dict]:
    """Totals of the background-traffic agents (traffic/stats_h*.json written by flowgen.py):
    flows started and failed per kind, UDP bytes sent and received. None without stats files."""
    import glob
    import json
    import os
    files = sorted(glob.glob(os.path.join(traffic_dir, "stats_*.json")))
    if not files:
        return None
    started: Dict[str, int] = {}
    failed: Dict[str, int] = {}
    udp_sent = udp_got = 0.0
    for f in files:
        try:
            with open(f, "r", encoding="utf-8") as fh:
                d = json.load(fh)
        except (OSError, ValueError):
            continue
        for k, v in (d.get("started") or {}).items():
            started[k] = started.get(k, 0) + int(v)
        for k, v in (d.get("failed") or {}).items():
            failed[k] = failed.get(k, 0) + int(v)
        udp_sent += float((d.get("sent_bytes") or {}).get("udp", 0))
        udp_got += float((d.get("sink") or {}).get("udp_bytes", 0))
    tcp_started = sum(started.get(k, 0) for k in ("tcp", "http"))
    tcp_failed = sum(failed.get(k, 0) for k in ("tcp", "http"))
    return dict(started=started, failed=failed,
                tcp_failed_share=round(tcp_failed / tcp_started, 4) if tcp_started else None,
                udp_delivered_share=round(udp_got / udp_sent, 4) if udp_sent else None)


def check_recording(cfg: Config, telemetry: str, scenario: str, topology: str = "fig3_1",
                    log: Callable[[str], None] = print) -> Dict:
    errors: List[str] = []
    warnings: List[str] = []
    events = read_scenario(scenario)
    kinds = [e["event"] for e in events]
    discard = [e for e in events if e["event"] == "discard"]
    if discard:
        errors.append(f"run discarded: {discard[0].get('reason')}")
    if "run_end" not in kinds and not discard:
        errors.append("scenario log has no run_end (run interrupted?)")
    starts = [e["t"] for e in events if e["event"] == "run_start"]
    warm = [e["t"] for e in events if e["event"] == "warmup_end"]
    topo = make_topology(topology)
    msgs = read_messages(telemetry)
    report: Dict = dict(messages=len(msgs), events=kinds)
    if not msgs:
        errors.append("no telemetry messages")
        return _finish(report, errors, warnings, log)
    ts = np.array([m.timestamp for m in msgs])
    span = float(ts.max() - ts.min()) if len(ts) > 1 else 0.0
    rate = (len(msgs) - 1) / span if span > 0 else 0.0
    report["messages_per_s"] = round(rate, 2)
    tick_s = cfg.telemetry.tick_ms / 1000.0
    if rate < 0.8 / tick_s:
        warnings.append(f"{rate:.1f} messages/s (expected about {1 / tick_s:.0f}): the Ryu app skipped ticks "
                        "(controller overloaded; see ryu.log and the CPU load)")
    delays = np.array([m.received_at - m.timestamp for m in msgs]) * 1000.0
    deadline = float(cfg.twin.deadline_ms)
    late_share = float((delays > deadline).mean())
    report["message_delay_ms"] = dict(median=round(float(np.median(delays)), 2),
                                      p95=round(float(np.percentile(delays, 95)), 2),
                                      deadline=deadline, late_share=round(late_share, 4))
    # twin replay (relative to run start, as build-dataset does)
    if not starts:
        errors.append("no run_start in the scenario log")
        return _finish(report, errors, warnings, log)
    t0 = starts[0]
    for m in msgs:
        m.timestamp -= t0
        m.received_at -= t0
    msgs = [m for m in msgs if m.tick >= 0]
    n_ticks = max(m.tick for m in msgs) + 1 if msgs else 0
    recs = run_twin(topo, cfg.twin, msgs, n_ticks, tick_s=tick_s)
    first = int(np.searchsorted(np.array([r.time for r in recs]) + t0, warm[0])) if warm else 0
    recs = recs[first:]
    if not recs:
        errors.append("no ticks after warm-up")
        return _finish(report, errors, warnings, log)
    accepted = np.array([r.accepted for r in recs])
    quar = np.array([r.quarantined for r in recs])
    fresh = np.array([r.freshness for r in recs])
    report["twin"] = dict(ticks=len(recs), missing_share=round(float(1 - accepted.mean()), 4),
                          quarantined_share=round(float(quar.mean()), 4),
                          freshness_median=round(float(np.median(fresh)), 3),
                          freshness_below_limit_share=round(float((fresh < cfg.twin.freshness_min).mean()), 4))
    if quar.mean() > 0.05:
        warnings.append(f"{100 * quar.mean():.1f} % of ticks quarantined (PTP skew > {cfg.twin.max_skew_ms} ms); "
                        "on one machine run the collector with --timestamp grid")
    if 1 - accepted.mean() > 0.2:
        why = ""
        if late_share > 0.2:
            why = (f": {100 * late_share:.0f} % of the messages came later than the twin's deadline of "
                   f"{deadline:.0f} ms after the tick end (median {np.median(delays):.0f} ms); the controller or "
                   "the collector is too slow for this traffic (other load on the machine? CPU governor? "
                   "see ЗАПУСК.md, section 6)")
        errors.append(f"{100 * (1 - accepted.mean()):.1f} % of ticks without an accepted message{why}")
    # missing features over applicable cells: in the raw messages (a feature that is measured
    # every k-th tick, e.g. flow tables with --flow-every 3, is missing in (k-1)/k of them) and
    # after the twin (last value kept for max_fill_ticks, then masked) -- what the model sees
    nv = np.stack([m.node_values for m in msgs]).astype(float)
    ev = np.stack([m.edge_values for m in msgs]).astype(float)
    na = node_applicability(topo.roles)
    ea = edge_applicability(topo.edge_types)
    XM_all = np.stack([r.node_mask for r in recs])
    EM_all = np.stack([r.edge_mask for r in recs])
    miss_node = {f: round(float(np.isnan(nv[:, na[:, j], j]).mean()), 3) for j, f in enumerate(NODE_FEATURE_NAMES)
                 if na[:, j].any()}
    miss_edge = {f: round(float(np.isnan(ev[:, ea[:, j], j]).mean()), 3) for j, f in enumerate(EDGE_FEATURE_NAMES)
                 if ea[:, j].any()}
    masked_node = {f: round(float(1.0 - XM_all[:, na[:, j], j].mean()), 3) for j, f in enumerate(NODE_FEATURE_NAMES)
                   if na[:, j].any()}
    masked_edge = {f: round(float(1.0 - EM_all[:, ea[:, j], j].mean()), 3) for j, f in enumerate(EDGE_FEATURE_NAMES)
                   if ea[:, j].any()}
    report["missing_share"] = dict(node=miss_node, edge=miss_edge)
    report["masked_share_after_twin"] = dict(node=masked_node, edge=masked_edge)
    for f in list(miss_node) + list(miss_edge):
        raw = miss_node.get(f, miss_edge.get(f))
        after = masked_node.get(f, masked_edge.get(f))
        if raw >= 0.999:
            errors.append(f"feature {f} is never measured")
        elif after > 0.3:
            warnings.append(f"feature {f} masked in {100 * after:.0f} % of applicable cells after the twin "
                            f"(missing in {100 * raw:.0f} % of the messages)")
    # labels and attack signatures (twin output after the warm-up)
    times = np.array([r.time for r in recs]) + t0
    labels = labels_from_scenario(events, times)
    report["ticks_by_class"] = {c: int((labels == k).sum()) for k, c in enumerate(CLASSES)}
    for k, c in enumerate(CLASSES[1:], start=1):
        if not (labels == k).any():
            warnings.append(f"no ticks of class {c} (run too short for a full cycle of attacks?)")
    X = np.stack([r.node_x for r in recs])
    XM = np.stack([r.node_mask for r in recs])
    E = np.stack([r.edge_x for r in recs])
    EM = np.stack([r.edge_mask for r in recs])
    Xn = np.where(XM, X, np.nan)
    En = np.where(EM, E, np.nan)
    roles = np.array([r.value for r in topo.roles])
    etypes = np.array([t.value for t in topo.edge_types])
    sel = dict(host=roles == Role.HOST.value, switch=roles == Role.SWITCH.value,
               controller=roles == Role.CONTROLLER.value, data=etypes == EdgeType.DATA.value,
               control=etypes == EdgeType.CONTROL.value)
    normal = labels == 0
    sig: Dict[str, List[Dict]] = {}
    # what a DDoS episode can move depends on how it was run (scenario params): the source entropy
    # at the victim rises with spoofed sources or several attackers, failed handshakes only with SYN
    # floods; an ICMP / UDP flood from one host moves the packet rate only
    starts = [e for e in events if e.get("event") == "attack_start"]
    kinds = {c: {(e.get("params") or {}).get("kind", (e.get("params") or {}).get("subtype")) for e in starts
                 if e.get("class") == c} for c in EXPECTED}
    ddos_multi = any(len(e.get("attacker") or []) > 1 for e in starts if e.get("class") == "DDoS")

    def expected_here(cls: str, feat: str) -> bool:
        k = kinds.get(cls, set())
        if cls == "DDoS":
            if feat == "src_entropy":
                return "syn_spoof" in k or ddos_multi
            if feat == "failed_handshake_share":
                return bool(k & {"syn", "syn_spoof"})
            if feat == "packet_rate":
                # floods with a new 5-tuple per packet mostly stop at the ingress switch (no rule yet,
                # Packet-In rate limit); the ones forwarded by rules raise the link rates
                return bool(k & {"udp_fixed", "icmp", "http_flood", "pulse", "reflection", None})
        if cls == "PolicyViolation" and feat == "priority_conflicts":
            return bool(k & {"acl_bypass", None})          # the only kind with a same-priority overlap
        return True

    for cls, items in EXPECTED.items():
        k = CLASSES.index(cls)
        att = labels == k
        if not att.any() or not normal.any():
            continue
        rows = []
        for kind, feat, which, direction in items:
            if not expected_here(cls, feat):
                continue
            arr = Xn[:, :, NODE_INDEX[feat]] if kind == "node" else En[:, :, EDGE_INDEX[feat]]
            elems = sel[which]
            if direction < 0:
                # elements at 0 in every measured tick (a switch that carries no traffic: no flow rules,
                # rule_age 0) would pin the per-tick minimum at 0; they cannot move down
                with np.errstate(all="ignore"):
                    idle = np.all((arr == 0) | np.isnan(arr), axis=0) & ~np.all(np.isnan(arr), axis=0)
                if (elems & ~idle).any():
                    elems = elems & ~idle
            s = _series(arr, elems, direction)
            with np.errstate(all="ignore"):
                m_att, m_norm = float(np.nanmedian(s[att])), float(np.nanmedian(s[normal]))
            moved = (m_att - m_norm) * direction > max(1e-9, 0.1 * abs(m_norm))
            rows.append(dict(feature=feat, where=which, normal_median=round(m_norm, 4), attack_median=round(m_att, 4),
                             expected="up" if direction > 0 else "down", moved=bool(moved)))
            if not moved:
                warnings.append(f"{cls}: {feat} ({which}) did not move {'up' if direction > 0 else 'down'} "
                                f"(normal {m_norm:.3g}, attack {m_att:.3g})")
        sig[cls] = rows
    report["attack_signatures"] = sig
    # background traffic: does the data plane carry TCP and UDP at all? (attacks make some flows
    # fail, so only a majority of failures is an error)
    import os
    tr = traffic_summary(os.path.join(os.path.dirname(os.path.abspath(scenario)), "traffic"))
    if tr is not None:
        report["traffic"] = tr
        share = tr["tcp_failed_share"]
        if share is not None and share > 0.9:
            errors.append(f"{100 * share:.0f} % of the background TCP / HTTP flows failed: the data plane does not "
                          "carry TCP between the hosts (with --datapath user: checksum offload, see stand/README.md)")
        elif share is not None and share > 0.3:
            warnings.append(f"{100 * share:.0f} % of the background TCP / HTTP flows failed (attacks make some flows "
                            "fail; much more than the share of attack time means an overloaded controller)")
        udp = tr["udp_delivered_share"]
        if udp is not None and udp < 0.1:
            errors.append(f"only {100 * udp:.0f} % of the background UDP bytes reached their receivers")
        elif udp is not None and udp < 0.5:
            warnings.append(f"only {100 * udp:.0f} % of the background UDP bytes reached their receivers")
    return _finish(report, errors, warnings, log)


def _finish(report: Dict, errors: List[str], warnings: List[str], log) -> Dict:
    report["errors"] = errors
    report["warnings"] = warnings
    report["verdict"] = "FAIL" if errors else ("CHECK" if warnings else "OK")
    log(f"messages: {report.get('messages')}, {report.get('messages_per_s', '—')} per s; "
        f"delay {report.get('message_delay_ms', {})}")
    if "twin" in report:
        log(f"twin: {report['twin']}")
    if "ticks_by_class" in report:
        log(f"ticks by class: {report['ticks_by_class']}")
    if report.get("traffic"):
        tr = report["traffic"]
        log(f"background traffic: flows started {tr['started']}, failed {tr['failed']}; "
            f"TCP/HTTP failed {tr['tcp_failed_share']}, UDP delivered {tr['udp_delivered_share']}")
    for cls, rows in report.get("attack_signatures", {}).items():
        for r in rows:
            log(f"  {cls:20s} {r['feature']:22s} {r['where']:10s} normal {r['normal_median']:<10g} "
                f"attack {r['attack_median']:<10g} expected {r['expected']:4s} -> {'yes' if r['moved'] else 'NO'}")
    for e in errors:
        log(f"ERROR: {e}")
    for w in warnings:
        log(f"warning: {w}")
    log(f"verdict: {report['verdict']}")
    return report
