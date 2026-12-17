"""Does every attack episode move the features its mechanics should move? For each episode of the
scenario logs and each expectation of its kind: the median of the feature over the episode (from 2 s
after its start to its end) against the median over the normal gap before it (from 20 s to 2 s before
the start, normal ticks only), at the elements the episode acts on -- the victim and its access link,
the attackers' access links and switches, the controller and its channels, the switch of an injected
rule. The twin is the one of the offline evaluation (configs/stand_offline.yaml; the data sets are built
the same way) on run_replay.jsonl, else run.jsonl. A feature "moved" when the difference in the expected
direction exceeds 10 % of the gap's median (any increase from 0).

    python stand/scripts/episode_signatures.py runs/stand/v2 [--out results/episode_signatures_v2.md]

Expectations marked (effect) are consequences that the class does not need (e.g. the tap of a mirror
receiving the copies); they are reported apart from the class signature.
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
for _p in (os.path.join(REPO, "src"), os.path.join(REPO, "stand", "mininet")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dt_catgard.config import load_config  # noqa: E402
from dt_catgard.data.build import make_topology  # noqa: E402
from dt_catgard.data.stand import read_messages, read_scenario  # noqa: E402
from dt_catgard.schema import EDGE_INDEX, NODE_INDEX  # noqa: E402
from dt_catgard.twin import run_twin  # noqa: E402

V1_KIND = {"FlowTableSaturation": "burst", "ControlPlaneFlood": "unknown_dst", "PolicyViolation": "acl_bypass"}
# kind -> [(feature, element, direction, statistic, effect?)]
# syn, syn_spoof, udp: a new 5-tuple per packet takes the Packet-In budget of the attacker's switch
# (500/s), so new background flows of the hosts on that switch get no rules; the rate on the attacker's
# link is the flood plus what is left of its background and need not rise (pilot 15.10: udp at 2 710 pkt/s
# per attacker 6 420 -> 6 160 pkt/s, syn at 5 736 pkt/s 6 010 -> 8 650) -- reported as an effect
EXPECT = {
    "syn": [("failed_handshake_share", "victim", +1), ("packet_in_rate", "controller", +1),
            ("packet_rate", "attacker_up", +1, "median", True)],
    "syn_spoof": [("failed_handshake_share", "victim", +1), ("src_entropy", "victim", +1),
                  ("packet_in_rate", "controller", +1), ("packet_rate", "attacker_up", +1, "median", True)],
    "udp": [("packet_in_rate", "controller", +1), ("packet_rate", "attacker_up", +1, "median", True)],
    "udp_fixed": [("packet_rate", "victim_down", +1), ("byte_rate", "victim_down", +1)],
    "icmp": [("packet_rate", "victim_down", +1)],
    "http_flood": [("byte_rate", "victim_up", +1), ("packet_rate", "victim_down", +1)],
    "slow_http": [("new_flow_share", "victim", +1), ("tcam_util", "victim_switch", +1)],
    "pulse": [("packet_rate", "victim_down", +1, "p95"), ("byte_rate", "victim_down", +1, "p95")],
    "reflection": [("byte_rate", "victim_down", +1), ("packet_rate", "victim_down", +1)],
    "burst": [("tcam_util", "attacker_switch", +1), ("flow_mod_rate", "controller", +1),
              ("rule_age", "attacker_switch", -1)],
    "keepalive": [("tcam_util", "attacker_switch", +1), ("flow_mod_rate", "controller", +1)],
    "unknown_dst": [("packet_in_rate", "controller", +1), ("packet_rate", "control_attacker_switch", +1)],
    "arp": [("packet_in_rate", "controller", +1), ("packet_rate", "control_attacker_switch", +1)],
    "acl_bypass": [("version_divergence", "rule_switch", +1), ("priority_conflicts", "rule_switch", +1)],
    "rewrite_tunnel": [("version_divergence", "rule_switch", +1)],
    "acl_tamper": [("version_divergence", "rule_switch", +1)],
    "mirror": [("version_divergence", "rule_switch", +1), ("byte_rate", "tap_down", +1, "median", True)],
    "hijack": [("version_divergence", "rule_switch", +1), ("byte_rate", "attacker_up", +1, "median", True)],
    "blackhole": [("version_divergence", "rule_switch", +1)],
}
KIND_ORDER = ["syn", "syn_spoof", "udp", "udp_fixed", "icmp", "http_flood", "slow_http", "pulse", "reflection",
              "burst", "keepalive", "unknown_dst", "arp", "acl_bypass", "rewrite_tunnel", "acl_tamper", "mirror",
              "hijack", "blackhole"]
CLASS_OF = {k: c for c, ks in (("DDoS", KIND_ORDER[:9]), ("FlowTableSaturation", KIND_ORDER[9:11]),
                               ("ControlPlaneFlood", KIND_ORDER[11:13]), ("PolicyViolation", KIND_ORDER[13:]))
            for k in ks}


def run_dirs(paths):
    out = []
    for p in paths:
        if os.path.exists(os.path.join(p, "scenario.jsonl")):
            out.append(p.rstrip("/"))
        else:
            out += sorted((os.path.dirname(s) for s in glob.glob(os.path.join(p, "*", "scenario.jsonl"))),
                          key=lambda d: (len(os.path.basename(d)), os.path.basename(d)))
    return out


def episodes_of(events):
    begin, out = {}, []
    for e in sorted(events, key=lambda x: x["t"]):
        if e["event"] == "attack_start":
            begin[e.get("id")] = e
        elif e["event"] == "attack_end" and e.get("id") in begin:
            st = begin.pop(e.get("id"))
            p = dict(st.get("params") or {})
            out.append(dict(id=st.get("id"), cls=st["class"], kind=p.get("kind") or p.get("subtype")
                            or V1_KIND.get(st["class"]), attackers=list(st.get("attacker") or []),
                            victim=st.get("victim"), params=p, t0=st["t"], t1=e["t"]))
    return out


def elements(topo, inv_hosts, ep, which):
    """('node'|'edge', [indices]) of an element spec for this episode, or None."""
    sw_of = {h: topo.attached_switch(h) for h in topo.hosts}
    v, atts, p = ep["victim"], ep["attackers"], ep["params"]
    try:
        if which == "victim":
            return "node", [topo.index[v]]
        if which == "victim_switch":
            return "node", [topo.index[sw_of[v]]]
        if which == "victim_down":
            return "edge", [topo.edge(sw_of[v], v)]
        if which == "victim_up":
            return "edge", [topo.edge(v, sw_of[v])]
        if which == "attacker_up":
            return "edge", [topo.edge(a, sw_of[a]) for a in atts]
        if which == "attacker_switch":
            return "node", sorted({topo.index[sw_of[a]] for a in atts})
        if which == "tap_down":
            return "edge", [topo.edge(sw_of[a], a) for a in atts]
        if which == "rule_switch":
            return "node", [topo.index[p["switch"]]]
        if which == "controller":
            return "node", [topo.index[topo.controller]]
        if which == "control_attacker_switch":
            return "edge", sorted({topo.control_edge(sw_of[a], True) for a in atts})
    except (KeyError, TypeError, ValueError):
        return None
    return None


def analyse(run, cfg_path):
    events = read_scenario(os.path.join(run, "scenario.jsonl"))
    tel = os.path.join(run, "run_replay.jsonl")
    if not os.path.exists(tel):
        tel = os.path.join(run, "run.jsonl")
    if not os.path.exists(tel):
        return []
    start = next((e for e in events if e["event"] == "run_start"), None)
    if start is None:
        return []
    cfg = load_config(cfg_path)
    topo = make_topology(start.get("topology") or "fig3_1")
    msgs = read_messages(tel)
    t0 = start["t"]
    for m in msgs:
        m.timestamp -= t0
        m.received_at -= t0
    msgs = [m for m in msgs if m.tick >= 0]
    if not msgs:
        return []
    tick_s = cfg.telemetry.tick_ms / 1000.0
    recs = run_twin(topo, cfg.twin, msgs, max(m.tick for m in msgs) + 1, tick_s=tick_s)
    times = np.array([r.time for r in recs]) + t0
    X = np.where(np.stack([r.node_mask for r in recs]), np.stack([r.node_x for r in recs]), np.nan)
    E = np.where(np.stack([r.edge_mask for r in recs]), np.stack([r.edge_x for r in recs]), np.nan)
    eps = episodes_of(events)
    busy = np.zeros(len(times), dtype=bool)
    for ep in eps:
        busy |= (times >= ep["t0"]) & (times < ep["t1"] + 5.0)
    out = []
    for ep in eps:
        att = (times >= ep["t0"] + 2.0) & (times < ep["t1"])
        base = (times >= ep["t0"] - 20.0) & (times < ep["t0"] - 2.0) & ~busy
        rows = []
        for item in EXPECT.get(ep["kind"], []):
            feat, which, direction = item[0], item[1], item[2]
            stat = item[3] if len(item) > 3 else "median"
            effect = bool(item[4]) if len(item) > 4 else False
            el = elements(topo, None, ep, which)
            if el is None or not att.any() or not base.any():
                rows.append(dict(feature=feat, where=which, moved=None, effect=effect))
                continue
            kind, idx = el
            arr = X[:, idx, NODE_INDEX[feat]] if kind == "node" else E[:, idx, EDGE_INDEX[feat]]
            with np.errstate(all="ignore"):
                s = np.nanmax(arr, axis=1) if direction > 0 else np.nanmin(arr, axis=1)
                f = (lambda v: np.nanpercentile(v, 95)) if stat == "p95" else np.nanmedian
                a, b = float(f(s[att])), float(f(s[base]))
            moved = None if np.isnan(a) or np.isnan(b) else bool((a - b) * direction > max(1e-9, 0.1 * abs(b)))
            rows.append(dict(feature=feat, where=which, stat=stat, base=b, attack=a, moved=moved, effect=effect))
        out.append(dict(run=os.path.basename(run), id=ep["id"], cls=ep["cls"], kind=ep["kind"], rows=rows,
                        measured=None))
    return out


def fmt(v):
    return "—" if v is None or (isinstance(v, float) and np.isnan(v)) else ("%.3g" % v)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--config", default="configs/stand_offline.yaml")
    ap.add_argument("--jobs", type=int, default=min(8, max(1, (os.cpu_count() or 2) // 2)))
    ap.add_argument("--episodes", action="store_true", help="also every episode with its values")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    runs = run_dirs(args.paths)
    if not runs:
        print("no scenario.jsonl under", " ".join(args.paths))
        return 1
    if args.jobs > 1 and len(runs) > 1:
        import functools
        import multiprocessing
        with multiprocessing.Pool(min(args.jobs, len(runs))) as pool:
            res = pool.map(functools.partial(analyse, cfg_path=args.config), runs)
    else:
        res = [analyse(r, args.config) for r in runs]
    eps = [e for r in res for e in r]
    L = ["# Подписи эпизодов атак: двигаются ли признаки, которые должна двигать механика атаки", "",
         "Прогоны: %s (%d), эпизодов: %d. Двойник офлайн-оценки (%s). Медиана признака во время эпизода (с 2 с после "
         "начала) против медианы нормального промежутка перед ним (от 20 до 2 с до начала), на элементах, на которые "
         "действует эпизод; «сдвинулся» — разница в ожидаемую сторону больше 10 %% медианы промежутка."
         % (", ".join(args.paths), len(runs), len(eps), args.config), "",
         "| Класс | вид | эпизодов | признак: доля эпизодов, где он сдвинулся | все признаки класса сдвинулись |",
         "|---|---|---|---|---|"]
    by = collections.defaultdict(list)
    for e in eps:
        by[e["kind"]].append(e)
    for kind in KIND_ORDER + sorted(set(by) - set(KIND_ORDER)):
        es = by.get(kind)
        if not es:
            continue
        parts = []
        for j, item in enumerate(EXPECT.get(kind, [])):
            vals = [e["rows"][j]["moved"] for e in es if j < len(e["rows"])]
            known = [v for v in vals if v is not None]
            label = "%s (%s%s)%s" % (item[0], item[1], ", p95" if len(item) > 3 and item[3] == "p95" else "",
                                     " (effect)" if len(item) > 4 and item[4] else "")
            parts.append("%s: %s" % (label, "%d/%d" % (sum(known), len(known)) if known else "—"))
        allm = [all(r["moved"] for r in e["rows"] if not r.get("effect")) for e in es
                if all(r["moved"] is not None for r in e["rows"] if not r.get("effect"))]
        L.append("| %s | %s | %d | %s | %s |" % (es[0]["cls"], kind, len(es), "; ".join(parts),
                                                 "%d/%d" % (sum(allm), len(allm)) if allm else "—"))
    if args.episodes:
        L += ["", "## Эпизоды", "", "| Прогон | № | вид | признак | промежуток | эпизод | сдвинулся |", "|---|---|---|---|---|---|---|"]
        for e in eps:
            for r in e["rows"]:
                L.append("| %s | %s | %s | %s (%s) | %s | %s | %s |" % (
                    e["run"], e["id"], e["kind"], r["feature"], r["where"], fmt(r.get("base")), fmt(r.get("attack")),
                    {True: "да", False: "НЕТ", None: "—"}[r["moved"]]))
    text = "\n".join(L) + "\n"
    print(text)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
