"""Timeline of one attack episode of a run with live response (stand/scripts/responder.py): attack traffic by
path (forwarded by rules, missing the tables, through unapproved rules), legitimate throughput and Packet-In of
the attackers' switches, from the run's raw snapshots through the same twin state as response_eval.py, with the
moments of the response: attack start, the context the policy was chosen on, the REST call, the rules visible
in the switches' tables, the attack traffic below half and below a tenth of its context value, and the
rollback. One figure per episode (the stand's figure of a response, e.g. for fig. 3.1 of the text).

    python stand/scripts/response_timeline.py runs/stand/v2r/r201 [--episodes 3 7] [--out results/timeline_v2r]

Without --episodes: every episode of the run that got a policy. Writes <out>/<run>_ep<id>_<method>.png and a
.json with the series.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
if os.path.join(REPO, "src") not in sys.path:
    sys.path.insert(0, os.path.join(REPO, "src"))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from dt_catgard.data.build import make_topology  # noqa: E402
from dt_catgard.experiments.response_stand import episodes_of, inventory_for  # noqa: E402
from dt_catgard.response.stand_context import StandTwinState  # noqa: E402
from response_eval import EFFECT_SHARE, HOLD_S, RECOVERY_SHARE, fast_primary, measure, primary, rules_in_tables  # noqa: E402

BEFORE_S, AFTER_S = 8.0, 6.0     # shown before the episode's start and after its end
NAMES = {"nsga2": "NSGA-II (колено)", "nsga2k": "NSGA-II (колено (2.17))", "nsga2r": "NSGA-II (колено среди восстанавливающих, (2.17′))",
         "greedy": "жадная блокировка", "template": "шаблон уровня 1", "none": "без ответа"}
# label sets of the figure: ru (default, as before) and kk (the dissertation's language)
LABELS = {
    "ru": dict(fwd="входит в сеть по правилам", miss="входит мимо таблиц", pv="через неутверждённые правила",
               delivered="доставлено жертве (счётчики порта, окно 1,5 с)", fast="то же за 0,3 с",
               y1="трафик атаки, пакетов/с", legit="легитимный трафик, Мбит/с", y2="Мбит/с",
               pin="Packet-In коммутаторов атакующих, 1/с", y3="Packet-In, 1/с", x="время от начала атаки, с",
               start="начало атаки", context="контекст", rest="вызов REST", visible="правила в таблицах",
               tenth="≤ 10 %", end="конец атаки", rollback="откат", episode="эпизод", synthesis="синтез", names=NAMES),
    "kk": dict(fwd="ережелер бойынша желіге кіреді", miss="кестелерден өтпей кіреді", pv="бекітілмеген ережелер арқылы",
               delivered="жәбірленушіге жеткізілді (порт есептегіштері, 1,5 с терезе)", fast="сол шама 0,3 с бойынша",
               y1="шабуыл трафигі, пакет/с", legit="заңды трафик, Мбит/с", y2="Мбит/с",
               pin="шабуылдаушы коммутаторлардың Packet-In, 1/с", y3="Packet-In, 1/с", x="шабуыл басталғаннан бергі уақыт, с",
               start="шабуылдың басталуы", context="контекст", rest="REST шақыруы", visible="ережелер кестелерде",
               tenth="≤ 10 %", end="шабуылдың аяқталуы", rollback="кері қайтару", episode="эпизод", synthesis="синтез",
               names={"nsga2": "NSGA-II («иілім»)", "nsga2k": "NSGA-II («иілім» (2.17))", "nsga2r": "NSGA-II («иілім», қалпына келтіретіндер арасында)",
                      "greedy": "Greedy бұғаттау", "template": "1-деңгей үлгісі", "none": "жауапсыз"}),
}


def series(run_dir, ids=None):
    events = [json.loads(l) for l in open(os.path.join(run_dir, "scenario.jsonl"), encoding="utf-8") if l.strip()]
    start = next(e for e in events if e["event"] == "run_start")
    topo_name = start.get("topology") or "fig3_1"
    state = StandTwinState(inventory_for(topo_name, int(start.get("tcam_capacity") or 20000)), make_topology(topo_name))
    eps = {e["id"]: e for e in episodes_of(events)}
    log = [json.loads(l) for l in open(os.path.join(run_dir, "responses.jsonl"), encoding="utf-8") if l.strip()]
    resp = {r["id"]: r for r in log if r.get("event") == "response"}
    back = {r["id"]: r for r in log if r.get("event") == "rollback"}
    want = [i for i in (ids or sorted(resp)) if i in resp and i in eps]
    out = {i: dict(t=[], fwd=[], miss=[], pv=[], legit=[], pin=[], delivered=[], fast=[], slow=[], visible=None)
           for i in want}
    last_b = None
    spans = [(e["t"] - 1.0, e["t_end"] + 12.0) for e in eps.values()]
    with gzip.open(os.path.join(run_dir, "snapshots.jsonl.gz"), "rt", encoding="utf-8") as fh:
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
            for i in want:
                ep, r, s = eps[i], resp[i], out[i]
                if not (ep["t"] - BEFORE_S <= t <= ep["t_end"] + AFTER_S):
                    continue
                if s["t"] and t - s["t"][-1] < 0.25:
                    continue
                m = measure(state, ep)
                s["t"].append(t)
                s["fwd"].append(m["fwd_attack_pps"])
                s["miss"].append(m["miss_attack_pps"])
                s["pv"].append(m["pv_attack_pps"])
                s["legit"].append(m["legit_mbps"])
                s["pin"].append(m["packet_in"])
                s["delivered"].append(m["delivered_attack_pps"])
                s["fast"].append(fast_primary(state, ep, ep["class"], m))
                s["slow"].append(primary(m, ep["class"]))
                targets = sorted({x["switch"] for x in r.get("rules") or [] if x["action"] != "restore_policy"})
                if s["visible"] is None and r.get("version") and t >= (r.get("t_install_sent") or 1e300) and \
                        (not targets or rules_in_tables(state, int(r["version"]), targets)):
                    s["visible"] = t
    rows = []
    for i in want:
        ep, r, s = eps[i], resp[i], out[i]
        t0 = ep["t"]
        tt = np.asarray(s["t"])
        fast, slow = np.asarray(s["fast"], dtype=float), np.asarray(s["slow"], dtype=float)
        pre = (tt >= t0 - 3.5) & (tt <= t0 - 0.5)
        base = float(fast[pre].mean()) if pre.any() else 0.0           # level before the attack
        k = np.searchsorted(tt, r["t_context"])
        ref = float(slow[k] - base) if len(slow) and k < len(slow) else None

        def first_below(share):
            """as response_eval: from the REST call, the first moment from which the quantity stays below
            share * its value at the context for HOLD_S"""
            if ref is None or ref <= 0 or not r.get("t_install_sent"):
                return None
            since = None
            for tv, v in zip(tt, fast - base):
                if tv < r["t_install_sent"] or tv >= ep["t_end"]:
                    continue
                if v <= share * ref:
                    since = tv if since is None else since
                    if tv - since >= HOLD_S:
                        return float(since - t0)
                else:
                    since = None
            return None
        rows.append(dict(
            run=os.path.basename(run_dir.rstrip("/")), id=i, cls=ep["class"], kind=(ep.get("params") or {}).get("kind"),
            method=r["method"], t=[float(x - t0) for x in s["t"]], fwd=s["fwd"], miss=s["miss"], pv=s["pv"],
            legit=s["legit"], packet_in=s["pin"], delivered=s["delivered"], end=float(ep["t_end"] - t0),
            context=float(r["t_context"] - t0),
            rest=None if not r.get("t_install_sent") else float(r["t_install_sent"] - t0),
            visible=None if s["visible"] is None else float(s["visible"] - t0),
            half=first_below(EFFECT_SHARE), tenth=first_below(RECOVERY_SHARE), fast=s["fast"],
            rollback=None if i not in back else float(back[i]["t_sent"] - t0), synthesis_ms=r.get("synthesis_ms")))
    return rows


def plot(row, path, lang="ru"):
    L = LABELS[lang]
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = np.asarray(row["t"])
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.0, 5.2), sharex=True, gridspec_kw=dict(height_ratios=[3, 2]))
    ax1.stackplot(t, row["fwd"], row["miss"], row["pv"], labels=[L["fwd"], L["miss"], L["pv"]],
                  colors=["#c0392b", "#e67e22", "#8e44ad"], alpha=0.85)
    if row["cls"] == "DDoS" and any(v is not None for v in row["delivered"]):
        # what reaches the victim (port counters): meters act here, rule counters do not show them
        ax1.plot(t, [np.nan if v is None else v for v in row["delivered"]], color="k", lw=1.2,
                 label=L["delivered"])
        ax1.plot(t, row["fast"], color="k", lw=0.6, alpha=0.6, label=L["fast"])
    ax1.set_ylabel(L["y1"])
    # (traffic entering the network is counted at the ingress; a policy downstream of it shows in what reaches
    # the victim, not here)
    pin = [np.nan if v is None else v for v in row["packet_in"]]
    ax2.plot(t, row["legit"], color="#2471a3", label=L["legit"])
    ax2.set_ylabel(L["y2"])
    ax3 = ax2.twinx()
    ax3.plot(t, pin, color="#7f8c8d", lw=1, ls="--", label=L["pin"])
    if row["cls"] in ("FlowTableSaturation", "ControlPlaneFlood"):
        ax3.plot(t, row["fast"], color="#7f8c8d", lw=0.6, alpha=0.7, label=L["fast"])
    ax3.set_ylabel(L["y3"])
    marks = [(0.0, L["start"], "k"), (row["context"], L["context"], "#555"), (row["rest"], L["rest"], "#1e8449"),
             (row["visible"], L["visible"], "#117a65"), (row["tenth"], L["tenth"], "#b03a2e"),
             (row["end"], L["end"], "k"), (row["rollback"], L["rollback"], "#555")]
    k = 0
    for x, lab, c in marks:
        if x is None:
            continue
        for ax in (ax1, ax2):
            ax.axvline(x, color=c, lw=0.8, ls=":")
        # labels at staggered heights so that close moments (context, REST call, rules visible) stay readable
        ax1.text(x, (0.97, 0.89, 0.81, 0.73, 0.65)[k % 5], " " + lab, transform=ax1.get_xaxis_transform(), va="top", ha="left",
                 fontsize=7, color=c, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75))
        k += 1
    ax1.legend(loc="center right", fontsize=7)   # top edge: the moment marks; the right middle is free of traffic
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax3.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="lower right", fontsize=7)
    ax2.set_xlabel(L["x"])
    ep = f"{row['id']}-{L['episode']}" if lang == "kk" else f"{L['episode']} {row['id']}"
    title = f"{row['run']}, {ep}: {row['cls']} ({row['kind']}), {L['names'].get(row['method'], row['method'])}"
    if row["synthesis_ms"] is not None:
        title += f"; {L['synthesis']} {row['synthesis_ms']:.0f} мс"
    ax1.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run_dir")
    ap.add_argument("--episodes", type=int, nargs="*", default=None)
    ap.add_argument("--out", default="results/timeline")
    ap.add_argument("--lang", choices=("ru", "kk"), default="ru", help="language of the figure labels")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    rows = series(args.run_dir, args.episodes)
    for row in rows:
        base = os.path.join(args.out, f"{row['run']}_ep{row['id']}_{row['method']}")
        plot(row, base + ".png", args.lang)
        with open(base + ".json", "w", encoding="utf-8") as fh:
            json.dump(row, fh)
        print(f"{base}.png  ({row['cls']} {row['kind']}, {row['method']}: REST {row['rest']}, visible {row['visible']}, "
              f"≤50 % {row['half']}, ≤10 % {row['tenth']} s after the start)")
    if not rows:
        print("no responses with an episode in", args.run_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
