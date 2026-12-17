"""stand/scripts/attack_catalog.py on scenario logs written the way stand/mininet/run_scenario.py writes them:
episodes, commands, background and the check of the parameters against a regeneration from the seed."""
import importlib.util
import json
import os
import random

from dt_catgard.collector.inventory import build_inventory
from dt_catgard.config import GeneratorCfg
from dt_catgard.topology import Topology

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("attack_catalog", os.path.join(REPO, "stand", "scripts",
                                                                             "attack_catalog.py"))
C = importlib.util.module_from_spec(spec)
spec.loader.exec_module(C)
A = C.attacks


def plan(seed, duration=900.0, gen=GeneratorCfg()):
    """run_scenario.plan_run (classes cycled, each cycle in a new seeded order)."""
    rng = random.Random(seed)
    out, t, order = [], gen.warmup_s, []
    while True:
        t += rng.uniform(*gen.normal_gap_s)
        d = rng.uniform(*gen.attack_duration_s)
        if t + d > duration - 5.0:
            return out
        if not order:
            order = list(A.ATTACK_CLASSES)
            rng.shuffle(order)
        out.append((order.pop(0), round(t, 3), round(d, 3)))
        t += d


def write_run(d, seed, tamper=False, attack_set="v2"):
    inv = json.loads(json.dumps(build_inventory(Topology.fig3_1(), tcam_capacity=20000)))
    p = plan(seed)
    t0 = 1.79e9
    occ, kinds = {}, []
    for cls, _, _ in p:
        kinds.append(A.kind_for(cls, seed, occ.get(cls, 0)) if attack_set == "v2" else None)
        occ[cls] = occ.get(cls, 0) + 1
    start = dict(event="run_start", t=t0, topology="fig3_1", seed=seed, duration_s=900.0, flows_per_s=61.9,
                 mean_flow_duration_s=18.6, warmup_s=30.0, tcam_capacity=20000, plan=[list(x) for x in p])
    if attack_set == "v2":
        start.update(attack_set="v2", kinds=kinds)
    ev = [start, dict(event="warmup_end", t=t0 + 30.1)]
    for i, (cls, off, dur) in enumerate(p):
        if attack_set == "v2":
            ep = A.plan_episode(cls, inv, random.Random(seed * 1000 + i), dur, kind=kinds[i])
        else:   # a v1 log: the hping3 kinds of DDoS and the ACL bypass only
            ep = A.plan_episode(cls, inv, random.Random(seed * 1000 + i), dur,
                                kind={"DDoS": "syn", "FlowTableSaturation": "burst", "ControlPlaneFlood": "unknown_dst",
                                      "PolicyViolation": "acl_bypass"}[cls])
            ep.params.pop("kind", None) if cls != "DDoS" else None
        params = json.loads(json.dumps(ep.params))
        if tamper and i == 0:
            k = next(k for k in sorted(params) if isinstance(params[k], (int, float)) and k != "port")
            params[k] += 1
        ev.append({"event": "attack_start", "t": t0 + off + 0.1, "class": cls, "id": i + 1,
                   "attacker": ep.attackers, "victim": ep.victim, "params": params})
        end = {"event": "attack_end", "t": t0 + off + 0.1 + dur, "class": cls, "id": i + 1}
        if attack_set == "v2" and kinds[i] in ("unknown_dst", "arp"):
            end["measured"] = {a: {"packets": int(ep.params["rate_pps"] * dur / len(ep.attackers)), "seconds": dur}
                               for a in ep.attackers}
        ev.append(end)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "scenario.jsonl"), "w") as fh:
        for e in ev:
            fh.write(json.dumps(e) + "\n")
    return p, kinds


def test_catalogue(tmp_path):
    p3, k3 = write_run(tmp_path / "s" / "r03", 3)
    p4, k4 = write_run(tmp_path / "s" / "r04", 4)
    os.makedirs(tmp_path / "s" / "r05")
    with open(tmp_path / "s" / "r05" / "scenario.jsonl", "w") as fh:
        fh.write(json.dumps(dict(event="run_start", t=1.0, topology="fig3_1", seed=5)) + "\n")
        fh.write(json.dumps(dict(event="discard", t=2.0, reason="switch s3 did not register")) + "\n")
    out = tmp_path / "cat.md"
    assert C.main([str(tmp_path / "s"), "--out", str(out)]) == 0
    text = out.read_text(encoding="utf-8")
    n = len(p3) + len(p4)
    assert "эпизодов: %d" % n in text and "совпали с журналом в %d из %d" % (n, n) in text
    assert "не учтены): r05" in text and "Набор атак: v2" in text
    for cls, kind in set(zip([c for c, _, _ in p3 + p4], k3 + k4)):          # every kind in the table
        cnt = sum(1 for (c, _, _), k in zip(p3 + p4, k3 + k4) if (c, k) == (cls, kind))
        assert "| %s | %s | %d |" % (C.SHORT[cls], C.KIND_NAME[kind], cnt) in text, (cls, kind)
    assert "attackgen.py" in text and "ovs-ofctl -O OpenFlow13" in text

    write_run(tmp_path / "t" / "r03", 3, tamper=True)                      # a logged parameter not from the seed
    assert C.main([str(tmp_path / "t"), "--out", str(out), "--no-episodes"]) == 0
    text = out.read_text(encoding="utf-8")
    assert "совпали с журналом в %d из %d" % (len(p3) - 1, len(p3)) in text and "## Эпизоды" not in text

    write_run(tmp_path / "v1" / "r03", 3, attack_set="v1")                  # a v1 log: no regeneration, scapy
    assert C.main([str(tmp_path / "v1"), "--out", str(out)]) == 0
    text = out.read_text(encoding="utf-8")
    assert "Набор атак: v1" in text and "совпали с журналом" not in text
    assert "dtcg_scapy_flood.py" in text and "| нарушение политики | обход ACL правилом выше приоритета |" in text
