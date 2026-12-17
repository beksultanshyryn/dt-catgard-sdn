"""Catalogue of the attack episodes of a series as they were executed, for the questions "which attacks,
which commands, how diverse": from the scenario log of every run (scenario.jsonl: attack_start with the
attackers, the victim and the parameters, attack_end; the same clock as the telemetry, the log the ticks are
labelled from), with the commands the stand ran for each episode and the background traffic of each run.

The commands are rebuilt from the logged parameters by the functions of stand/mininet/attacks.py that
run_episode uses (hping_cmd, the scapy script SCAPY_FLOOD, pv_flow_cmds / pv_del_cmds, iperf3). The
parameters of every episode are a pure function of the run's seed (plan_episode with
random.Random(seed * 1000 + i)); the report says for how many logged episodes a regeneration from the seed
gives the same parameters. Reads only scenario.jsonl, no root needed. From the repository root with the venv
active:

    python stand/scripts/attack_catalog.py runs/stand/s2 --out results/attack_catalog_s2.md
    python stand/scripts/attack_catalog.py runs/stand/s2/r14 runs/stand/s2/r15 runs/stand/s2/r16   # some runs
    python stand/scripts/attack_catalog.py runs/stand/s2 --no-episodes     # summary only

Runs that were discarded (event "discard") or have no attack_start are listed but not counted.
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import math
import os
import random
import statistics
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
for _p in (os.path.join(REPO, "src"), os.path.join(REPO, "stand", "mininet")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dt_catgard.collector.inventory import build_inventory, topology_from_args  # noqa: E402

import attacks  # noqa: E402

SHORT = {"DDoS": "DDoS", "FlowTableSaturation": "переполнение таблиц потоков",
         "ControlPlaneFlood": "флуд плоскости управления", "PolicyViolation": "нарушение политики"}
KIND_NAME = {
    "syn": "SYN-флуд", "syn_spoof": "SYN-флуд с подменой адреса источника", "udp": "UDP-флуд (новый порт на пакет)",
    "udp_fixed": "объёмный UDP-флуд (один 5-кортеж)", "icmp": "ICMP-флуд", "http_flood": "HTTP-флуд",
    "slow_http": "медленный HTTP", "pulse": "импульсный UDP", "reflection": "отражённый с усилением",
    "burst": "новые 5-кортежи с высокой интенсивностью", "keepalive": "удержание правил до предела таблицы",
    "unknown_dst": "UDP на несуществующие адреса", "arp": "ARP-флуд",
    "acl_bypass": "обход ACL правилом выше приоритета", "rewrite_tunnel": "туннель с подменой заголовков",
    "acl_tamper": "удаление или изменение правила ACL", "mirror": "зеркалирование трафика сервера",
    "hijack": "перехват сервиса", "blackhole": "блокировка сервиса или хоста",
}
# main intensity parameter of each kind: (params key, unit), and what the generators report
RATE = {"syn": ("rate_pps", "пакетов/с на атакующего"), "syn_spoof": ("rate_pps", "пакетов/с на атакующего"),
        "udp": ("rate_pps", "пакетов/с на атакующего"), "udp_fixed": ("rate_pps", "пакетов/с на атакующего"),
        "icmp": ("rate_pps", "пакетов/с на атакующего"), "http_flood": ("rate_rps", "запросов/с на атакующего"),
        "slow_http": ("conns", "соединений на атакующего"), "pulse": ("burst_pps", "пакетов/с в импульсе"),
        "reflection": ("rate_pps", "запросов/с"), "burst": ("new_flows_per_s", "новых 5-кортежей/с"),
        "keepalive": ("new_flows_per_s", "новых 5-кортежей/с"), "unknown_dst": ("rate_pps", "пакетов/с"),
        "arp": ("rate_pps", "пакетов/с"), "acl_bypass": ("exfil_mbps", "Мбит/с выгрузки"),
        "rewrite_tunnel": ("exfil_mbps", "Мбит/с выгрузки"), "acl_tamper": ("exfil_mbps", "Мбит/с выгрузки")}


V1_KIND = {"FlowTableSaturation": "burst", "ControlPlaneFlood": "unknown_dst", "PolicyViolation": "acl_bypass"}


def kind_of(params, cls=None):
    """Kind of an episode; attack set v1 logged it only for DDoS (kind) and policy violation (subtype)."""
    return params.get("kind") or params.get("subtype") or V1_KIND.get(cls)


def run_dirs(paths):
    out = []
    for p in paths:
        if os.path.exists(os.path.join(p, "scenario.jsonl")):
            out.append(p.rstrip("/"))
        else:
            out += sorted((os.path.dirname(s) for s in glob.glob(os.path.join(p, "*", "scenario.jsonl"))),
                          key=lambda d: (len(os.path.basename(d)), os.path.basename(d)))
    return out


def read_run(run):
    with open(os.path.join(run, "scenario.jsonl"), encoding="utf-8") as fh:
        events = [json.loads(line) for line in fh if line.strip()]
    events.sort(key=lambda e: e.get("t", 0.0))
    start = next((e for e in events if e.get("event") == "run_start"), {})
    discard = next((e for e in events if e.get("event") == "discard"), None)
    begin, episodes = {}, []
    for e in events:
        if e.get("event") == "attack_start":
            begin[e.get("id")] = e
        elif e.get("event") == "attack_end" and e.get("id") in begin:
            st = begin.pop(e.get("id"))
            episodes.append(dict(id=st.get("id"), cls=st["class"], attackers=list(st.get("attacker") or []),
                                 victim=st.get("victim"), params=dict(st.get("params") or {}),
                                 t0=st["t"], t1=e["t"], measured=e.get("measured")))
    episodes.sort(key=lambda x: x["t0"])
    return dict(run=os.path.basename(run), start=start, discard=discard, episodes=episodes)


_INV = {}


def inventory(topology, tcam):
    key = (topology, tcam)
    if key not in _INV:
        inv = build_inventory(topology_from_args(topology), tcam_capacity=tcam)
        _INV[key] = json.loads(json.dumps(inv))           # as the run wrote and read it
    return _INV[key]


def plan_index(ep, plan, used):
    """Index i of the episode in the run plan (seed * 1000 + i seeds its parameters): attack ids count the
    started episodes from 1; checked against the class of the plan entry, else the next unused entry of
    the same class."""
    i = (ep["id"] - 1) if isinstance(ep["id"], int) else None
    if i is not None and 0 <= i < len(plan) and plan[i][0] == ep["cls"] and i not in used:
        return i
    for j, p in enumerate(plan):
        if j not in used and p[0] == ep["cls"]:
            return j
    return None


def commands(ep, inv, seed, i, planned_s, attack_set):
    """The commands run_episode ran for this episode."""
    e = attacks.Episode(ep["cls"], ep["attackers"], ep["victim"], planned_s, ep["params"])
    run_seed = seed * 1000 + i if (seed is not None and i is not None) else 0
    if attack_set == "v2":
        return attacks.episode_commands(e, inv, run_seed, tag="ep%03d" % ep["id"])
    # attack set v1 (series s1-s6, before 15.10.2026): hping3 kinds and the ACL bypass are built as now;
    # the control-plane flood was a scapy script
    hosts = inv["hosts"]
    if e.cls == "ControlPlaneFlood":
        return ["%s: python3 /tmp/dtcg_scapy_flood.py %s-eth0 %f %f %s %s" % (
            a, a, e.params["rate_pps"] / len(e.attackers), e.duration, run_seed * 100 + k, e.params["net"])
            for k, a in enumerate(e.attackers)]
    if e.cls == "PolicyViolation":
        srv = e.params["server"]
        out = ["root: " + " ".join(c) for c in attacks.pv_flow_cmds(e, inv)]
        out.append("%s: iperf3 -s -D -p %d" % (srv, e.params["port"]))
        out.append("%s: iperf3 -c %s -p %d -R -t %d -b %.3fM" % (
            e.attackers[0], hosts[srv]["ip"], e.params["port"], max(1, int(math.ceil(e.duration))),
            e.params["exfil_mbps"]))
        out += ["root (в конце): " + " ".join(c) for c in attacks.pv_del_cmds(e, inv)]
        return out
    return attacks.episode_commands(e, inv, run_seed)


def achieved(x):
    """Intensity the generators report (attack_end.measured), in the unit of RATE[kind], or None."""
    m = x.get("measured") or {}
    kind = kind_of(x["params"], x["cls"])
    gens = [v for k, v in m.items() if not k.startswith("refl_")]
    if not gens:
        return None
    secs = max(1e-9, max(float(v.get("seconds") or 0) for v in gens))
    if kind == "http_flood":
        return sum(v.get("requests", 0) for v in gens) / secs / max(1, len(gens))
    if kind == "slow_http":
        return sum(v.get("open_max", 0) for v in gens) / max(1, len(gens))
    if kind == "keepalive":
        return max(v.get("flows", 0) for v in gens) / secs
    if kind in ("unknown_dst", "arp", "reflection"):
        return sum(v.get("packets", 0) for v in gens) / secs
    if kind == "pulse":
        return None
    return None


def spread(values, fmt="%.0f"):
    if not values:
        return "—"
    return "%s–%s (медиана %s)" % (fmt % min(values), fmt % max(values), fmt % statistics.median(values))


def counts(values, order=None):
    c = collections.Counter(values)
    keys = order or sorted(c, key=lambda k: (str(type(k)), k))
    return ", ".join("%s: %d" % (k, c[k]) for k in keys if c.get(k))


def code_version():
    try:
        return subprocess.check_output(["git", "-C", REPO, "log", "-1", "--format=%h %ad", "--date=short", "--",
                                        "stand/mininet/attacks.py"], stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "?"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("paths", nargs="+", help="series directories (runs/stand/s2) or run directories")
    ap.add_argument("--topology", default="fig3_1", help="if the scenario log does not name it")
    ap.add_argument("--no-episodes", action="store_true", help="only the summary, without the episode list")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    runs = [read_run(r) for r in run_dirs(args.paths)]
    if not runs:
        print("no scenario.jsonl under", " ".join(args.paths))
        return 1
    used_runs = [r for r in runs if r["discard"] is None and r["episodes"]]
    rows, same, checked, per_run, sets = [], 0, 0, [], set()
    for r in used_runs:
        st = r["start"]
        topo = st.get("topology") or args.topology
        inv = inventory(topo, st.get("tcam_capacity"))
        plan = [tuple(p) for p in (st.get("plan") or [])]
        seed = st.get("seed")
        aset = st.get("attack_set", "v1")
        sets.add(aset)
        taken = set()
        for ep in r["episodes"]:
            i = plan_index(ep, plan, taken) if plan else None
            if i is not None:
                taken.add(i)
            planned = plan[i][2] if i is not None else ep["t1"] - ep["t0"]
            if seed is not None and i is not None and aset == "v2":
                regen = attacks.plan_episode(ep["cls"], inv, random.Random(seed * 1000 + i), planned,
                                             kind=kind_of(ep["params"], ep["cls"]))
                checked += 1
                same += int(regen.attackers == ep["attackers"] and regen.victim == ep["victim"]
                            and json.loads(json.dumps(regen.params)) == ep["params"])
            rows.append(dict(ep, run=r["run"], topo=topo, seed=seed, i=i, planned=planned,
                             actual=ep["t1"] - ep["t0"], offset=ep["t0"] - st.get("t", ep["t0"]),
                             cmds=commands(ep, inv, seed, i, planned, aset)))
        per_run.append((r["run"], topo, seed, st.get("flows_per_s"), st.get("mean_flow_duration_s"),
                        collections.Counter(ep["cls"] for ep in r["episodes"])))

    L = ["# Каталог эпизодов атак стенда", ""]
    topos = sorted(set(x[1] for x in per_run))
    L.append("Источник: журналы сценария (scenario.jsonl) прогонов %s; прогонов с эпизодами: %d; эпизодов: %d; "
             "топология: %s. Интенсивности — заданные (номинальные) значения команд; длительность — по журналу "
             "(attack_start … attack_end). Команды восстановлены из параметров журнала функциями "
             "stand/mininet/attacks.py (последнее изменение файла: %s), которыми их строит run_episode."
             % (", ".join(args.paths), len(used_runs), len(rows), ", ".join(topos), code_version()))
    L.append("")
    L.append("Набор атак: %s." % ", ".join(sorted(sets)))
    if checked:
        L.append("")
        L.append("Параметры, повторно сгенерированные по seed прогона, совпали с журналом в %d из %d эпизодов."
                 % (same, checked))
    skipped = [r["run"] for r in runs if r not in used_runs]
    if skipped:
        L.append("")
        L.append("Без эпизодов или отброшены (не учтены): %s." % ", ".join(skipped))
    L += ["", "## Классы и виды", "",
          "| Класс | вид | эпизодов | атакующих в эпизоде | разных атакующих / жертв | интенсивность (задано) "
          "| интенсивность (сообщили генераторы) | длительность, с |",
          "|---|---|---|---|---|---|---|---|"]
    by = collections.defaultdict(list)
    for x in rows:
        by[x["cls"]].append(x)
    for cls in attacks.ATTACK_CLASSES:
        es = by.get(cls, [])
        order = list(attacks.KINDS.get(cls, ())) + sorted(set(kind_of(x["params"], cls) or "?" for x in es)
                                                         - set(attacks.KINDS.get(cls, ())))
        for kind in order:
            ks = [x for x in es if (kind_of(x["params"], cls) or "?") == kind]
            if not ks:
                continue
            natt = counts([len(x["attackers"]) for x in ks])
            atts = len(set(a for x in ks for a in x["attackers"]))
            vics = len(set(x["victim"] for x in ks if x["victim"]))
            key, unit = RATE.get(kind, (None, ""))
            rate = (spread([float(x["params"][key]) for x in ks if key in x["params"]],
                           "%.2f" if key == "exfil_mbps" else "%.0f") + " " + unit) if key else "—"
            got = [v for v in (achieved(x) for x in ks) if v is not None]
            L.append("| %s | %s | %d | %s | %d / %s | %s | %s | %s |" % (
                SHORT[cls], KIND_NAME.get(kind, kind), len(ks), natt, atts, vics if vics else "—", rate,
                spread(got) if got else "—", spread([x["actual"] for x in ks])))
    lam = [x[3] for x in per_run if x[3] is not None]
    dur = [x[4] for x in per_run if x[4] is not None]
    L += ["", "## Фон (нормальный трафик) по прогонам", "",
          "Поток — TCP, UDP, HTTP или ping (stand/mininet/traffic.py, flowgen.py); прибытие по Пуассону. "
          "Интенсивность прибытия: %s потоков/с; средняя длительность потока: %s с."
          % (spread(lam, "%.1f"), spread(dur, "%.1f")), "",
          "| Прогон | топология | seed | потоков/с | средняя длительность потока, с | эпизодов по классам |",
          "|---|---|---|---|---|---|"]
    for run, topo, seed, fl, md, c in per_run:
        L.append("| %s | %s | %s | %s | %s | %s |" % (run, topo, seed, fl, md, ", ".join(
            "%s %d" % (SHORT[k], c[k]) for k in attacks.ATTACK_CLASSES if c.get(k))))
    if not args.no_episodes:
        L += ["## Эпизоды", ""]
        for run in [x[0] for x in per_run]:
            es = [x for x in rows if x["run"] == run]
            L.append("### %s" % run)
            L.append("")
            for x in es:
                p = " ".join("%s=%s" % kv for kv in sorted(x["params"].items()))
                L.append("- **%d. %s, %s**: %s → %s; начало через %.1f с после старта прогона; %.1f с; %s" % (
                    x["id"], SHORT[x["cls"]], KIND_NAME.get(kind_of(x["params"], x["cls"]), "?"),
                    ",".join(x["attackers"]) or "—", x["victim"] or "контроллер", x["offset"], x["actual"], p))
                if x.get("measured"):
                    L.append("  - сообщили генераторы: `%s`" % json.dumps(x["measured"], sort_keys=True))
                for c in x["cmds"]:
                    L.append("  - `%s`" % c)
            L.append("")
    text = "\n".join(L) + "\n"
    print(text if not args.out else "\n".join(L[:L.index("## Фон (нормальный трафик) по прогонам")]))
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(text)
        print("written:", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
