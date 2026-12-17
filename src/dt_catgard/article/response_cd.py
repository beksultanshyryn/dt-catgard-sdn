"""R1 of the article protocol: exact collateral damage (CD) of the installed responses in the paired series v2p, from
labels outside the observation channel (definition in docs/article_log.md, 31.10.2026, written before the computation).

Legitimate traffic: the flow schedules of the traffic generators (traffic/sched_h*.json; start relative to the
run_start of scenario.jsonl). Response rules: responses.jsonl (active from t_install_ack to the first of rollback t_ack
and hard_timeout). A rule acts on a flow if the flow passes the rule's switch on its shortest path in the topology and
response.rules.match_flow holds there (in_port = the previous node of the path), as the twin evaluates rules.
Per episode window [attack start, max(attack end, removal of the last rule of the response)]:
  CD_drop  = planned legitimate bytes of the flows while a matching drop rule is active / planned legitimate bytes of
             the whole network in the window (exact part);
  CD_meter = the same for matching meter rules over the time not already dropped (an upper bound of the metered loss).
The paired comparison is CD_drop of the knee policy (nsga2) against Greedy, episode by episode (same seed, same
scenario). The label audit compares the attack generators' own logs (attacks/ep*.json) with the scenario log.

    python -m dt_catgard.article.response_cd [--series runs/stand/v2p] [--out results/article]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from ..response.context import FlowAggregate, Rule
from ..response.rules import match_flow
from ..topology import Topology

PORTS = {"tcp": ("tcp", 5001), "udp": ("udp", 5002), "http": ("tcp", 8000), "ping": ("icmp", None)}


def _intervals_union(iv: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
    out = []
    for a, b in sorted(iv):
        if b <= a:
            continue
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def _overlap(iv: List[Tuple[float, float]], a: float, b: float) -> float:
    return sum(max(0.0, min(y, b) - max(x, a)) for x, y in iv)


def _minus(iv: List[Tuple[float, float]], cut: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
    """Intervals iv without the (union) intervals cut."""
    out = []
    for a, b in iv:
        pieces = [(a, b)]
        for c, d in cut:
            nxt = []
            for x, y in pieces:
                if d <= x or c >= y:
                    nxt.append((x, y))
                else:
                    if c > x:
                        nxt.append((x, c))
                    if d < y:
                        nxt.append((d, y))
            pieces = nxt
        out.extend(pieces)
    return out


def load_run(run: Path, topo: Topology):
    scen = [json.loads(l) for l in open(run / "scenario.jsonl")]
    t0 = next(e["t"] for e in scen if e.get("event") == "run_start")
    starts = {e["id"]: e for e in scen if e.get("event") == "attack_start"}
    ends = {e["id"]: e["t"] for e in scen if e.get("event") == "attack_end"}
    ip_host = {f"10.0.0.{h[1:]}": h for h in topo.hosts}
    flows = []
    for f in sorted(glob.glob(str(run / "traffic" / "sched_h*.json"))):
        src = os.path.basename(f)[6:-5]
        for s in json.load(open(f)):
            dst = ip_host.get(s["dst"])
            if dst is None or s["rate_bps"] <= 0:
                continue
            proto, dport = PORTS[s["kind"]]
            a = t0 + s["start"]
            flows.append(dict(agg=FlowAggregate(src=src, dst=dst, proto=proto, dport=dport, pkt_rate=0.0,
                                                byte_rate=s["rate_bps"] / 8.0, path=topo.path(src, dst),
                                                suspicion=0.0),
                              t=(a, a + s["duration"]), bytes_s=s["rate_bps"] / 8.0))
    resp, rollback = {}, {}
    p = run / "responses.jsonl"
    if p.exists():
        for l in open(p):
            e = json.loads(l)
            if e.get("event") == "response" and not e.get("error"):
                resp[e["id"]] = e
            elif e.get("event") == "rollback":
                rollback[e["id"]] = e.get("t_ack") or e.get("t_sent")
    episodes = [dict(id=i, cls=e["class"], kind=e.get("params", {}).get("kind"), t0=e["t"], t1=ends.get(i, e["t"]))
                for i, e in sorted(starts.items())]
    return flows, episodes, resp, rollback


def rule_windows(e: Dict, rollback_t) -> List[Tuple[Rule, float, float]]:
    out = []
    t_on = e.get("t_install_ack") or e.get("t_install_sent")
    for r in e.get("rules", []):
        if r["action"] not in ("drop", "meter"):
            continue
        t_off = rollback_t if rollback_t is not None else float("inf")
        if r.get("hard_timeout"):
            t_off = min(t_off, t_on + float(r["hard_timeout"]))
        rule = Rule(switch=r["switch"], match=r["match"], action=r["action"], priority=int(r["priority"]),
                    rate_limit_pps=r.get("rate_limit_pps"))
        out.append((rule, t_on, t_off))
    return out


def episode_cd(flows, ep: Dict, response: Dict, rollback_t) -> Dict:
    rw = rule_windows(response, rollback_t)
    w0 = ep["t0"]
    w1 = max([ep["t1"]] + [t1 for _, _, t1 in rw if np.isfinite(t1)])
    den = drop = meter = 0.0
    for f in flows:
        fa, fb = f["t"]
        if fb <= w0 or fa >= w1:
            continue
        den += f["bytes_s"] * max(0.0, min(fb, w1) - max(fa, w0))
        path = f["agg"].path
        d_iv, m_iv = [], []
        for rule, a, b in rw:
            if rule.switch not in path:
                continue
            k = path.index(rule.switch)
            if not match_flow(rule, f["agg"], path[k - 1] if k > 0 else None):
                continue
            iv = (max(a, fa, w0), min(b, fb, w1))
            (d_iv if rule.action == "drop" else m_iv).append(iv)
        d_u = _intervals_union(d_iv)
        drop += f["bytes_s"] * _overlap(d_u, w0, w1)
        m_u = _minus(_intervals_union(m_iv), d_u)
        meter += f["bytes_s"] * _overlap(m_u, w0, w1)
    return dict(window_s=w1 - w0, legit_bytes=den, cd_drop=drop / den if den else float("nan"),
                cd_meter_upper=meter / den if den else float("nan"), n_rules=len(rw))


def audit(series: Path, topo: Topology, n: int = 50, seed: int = 2026) -> Dict:
    rows = []
    for run in sorted(glob.glob(str(series / "*" / "r5*"))):
        scen = [json.loads(l) for l in open(Path(run) / "scenario.jsonl")]
        st = {e["id"]: e for e in scen if e.get("event") == "attack_start"}
        en = {e["id"]: e["t"] for e in scen if e.get("event") == "attack_end"}
        for f in glob.glob(str(Path(run) / "attacks" / "ep*.json")):
            i = int(os.path.basename(f)[2:5])
            g = json.load(open(f))
            if i in st and "t_start" in g and "t_end" in g:
                rows.append(dict(run=run, id=i, kind=st[i].get("params", {}).get("kind"),
                                 d_start=g["t_start"] - st[i]["t"], d_end=g["t_end"] - en.get(i, np.nan)))
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(rows), size=min(n, len(rows)), replace=False) if rows else []
    sample = [rows[k] for k in sorted(pick)]
    ds = np.array([r["d_start"] for r in sample])
    de = np.array([r["d_end"] for r in sample])
    return dict(with_logs=len(rows), sampled=len(sample),
                d_start_s=dict(median=float(np.median(ds)), p95_abs=float(np.percentile(np.abs(ds), 95)),
                               max_abs=float(np.abs(ds).max())) if len(ds) else None,
                d_end_s=dict(median=float(np.nanmedian(de)), p95_abs=float(np.nanpercentile(np.abs(de), 95)),
                             max_abs=float(np.nanmax(np.abs(de)))) if len(de) else None,
                kinds=sorted({r["kind"] for r in sample}))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", default="runs/stand/v2p")
    ap.add_argument("--out", default="results/article")
    a = ap.parse_args()
    series = Path(a.series)
    topo = Topology.fig3_1()
    per = {}
    for arm in ("greedy", "nsga2"):
        for run in sorted(glob.glob(str(series / arm / "r5*"))):
            flows, episodes, resp, rb = load_run(Path(run), topo)
            for ep in episodes:
                if ep["id"] not in resp:
                    continue
                r = episode_cd(flows, ep, resp[ep["id"]], rb.get(ep["id"]))
                per[(arm, os.path.basename(run), ep["id"])] = r | dict(cls=ep["cls"], kind=ep["kind"])
    keys = sorted({(run, i) for (arm, run, i) in per if (("greedy", run, i) in per and ("nsga2", run, i) in per)})
    g = np.array([per[("greedy",) + k]["cd_drop"] for k in keys])
    k_ = np.array([per[("nsga2",) + k]["cd_drop"] for k in keys])
    from scipy.stats import wilcoxon
    d = k_ - g
    p = float(wilcoxon(k_, g, alternative="less", zero_method="wilcox").pvalue) if np.any(d != 0) else 1.0
    gm = np.array([per[("greedy",) + k]["cd_meter_upper"] for k in keys])
    km = np.array([per[("nsga2",) + k]["cd_meter_upper"] for k in keys])
    by_cls = {}
    for c in sorted({per[("greedy",) + k]["cls"] for k in keys}):
        sel = [j for j, k in enumerate(keys) if per[("greedy",) + k]["cls"] == c]
        by_cls[c] = dict(n=len(sel), greedy_median=float(np.median(g[sel])), knee_median=float(np.median(k_[sel])),
                         greedy_mean=float(np.mean(g[sel])), knee_mean=float(np.mean(k_[sel])))
    out = dict(pairs=len(keys), cd_drop=dict(greedy_median=float(np.median(g)), knee_median=float(np.median(k_)),
                                             greedy_mean=float(np.mean(g)), knee_mean=float(np.mean(k_)),
                                             diff_median=float(np.median(d)), wilcoxon_p_one_sided=p,
                                             knee_lower=int((d < 0).sum()), equal=int((d == 0).sum()),
                                             knee_higher=int((d > 0).sum())),
               cd_meter_upper=dict(greedy_median=float(np.median(gm)), knee_median=float(np.median(km)),
                                   greedy_mean=float(np.mean(gm)), knee_mean=float(np.mean(km))),
               by_class=by_cls, audit=audit(series, topo),
               episodes={f"{arm}/{run}/ep{i}": v for (arm, run, i), v in sorted(per.items())})
    o = Path(a.out)
    o.mkdir(parents=True, exist_ok=True)
    (o / "r1_cd_v2p.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "episodes"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
