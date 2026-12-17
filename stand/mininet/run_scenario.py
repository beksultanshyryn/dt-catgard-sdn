"""One testbed run: network, checks, warm-up, normal gaps and attack episodes, scenario log.

    sudo -E env PYTHONPATH=src python3 stand/mininet/run_scenario.py --topology fig3_1 \
        --duration 1200 --seed 1 --log runs/r01/scenario.jsonl --inventory runs/inventory_fig3_1.json

Ryu (stand/ryu_app/dtcg_ryu.py) and the collector (python -m dt_catgard.collector.service)
must already run (see stand/README.md). Steps:
  1. start the Mininet network (topo.py), set OVS flow-table limits and protect the controller
     connection (Packet-In rate limit, inactivity probe: topo.controller_protection);
  2. wait until every switch has registered with Ryu and the LLDP topology matches the
     configuration (GET /dtcg/state);
  3. run_start, normal traffic only for the warm-up (GeneratorCfg.warmup_s), wait until the
     collector's telemetry file shows a formed initial state (every switch reported), warmup_end;
  4. alternate normal gaps and attack episodes (classes cycled in a seeded random order)
     until --duration; run_end; stop everything.
A run is DISCARDED (event "discard" with the reason, no run_end) if: the topology does not
match the configuration; a switch did not register; the twin did not form its initial
state; the warm-up was not completed (section 3.1).

Times in the log are time.time() of this machine; on one machine this is the clock of the
Ryu app as well (PTP note in stand/README.md). run_start is aligned to the 100 ms grid.
Leftovers are removed with safe_cleanup(), never with `mn -c`, which would kill the Ryu app.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from typing import Dict, List, Optional, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
for p in (HERE, os.path.join(REPO, "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from dt_catgard.collector.inventory import build_inventory, save_inventory, topology_from_args  # noqa: E402
from dt_catgard.collector.labels import ScenarioLog  # noqa: E402
from dt_catgard.config import GeneratorCfg  # noqa: E402

import attacks  # noqa: E402
import traffic  # noqa: E402


LLDP_GRACE_S = 10.0     # a topology deviation shorter than this does not discard the run


class Discard(Exception):
    """A rejection criterion of section 3.1 was met."""


# ------------------------------------------------------------------ planning
def plan_run(duration_s: float, warmup_s: float, seed: int, gap_s=(30.0, 90.0), attack_s=(20.0, 60.0),
             classes=attacks.ATTACK_CLASSES) -> List[Tuple[str, float, float]]:
    """Seeded plan of (class, start offset after run start, duration) episodes.

    ASSUMPTION: normal gaps uniform in [30, 90] s and attacks uniform in [20, 60] s
    (GeneratorCfg.normal_gap_s / attack_duration_s); classes are cycled, each cycle in a
    new random order; an episode that would not end 5 s before the end of the run is not
    started.
    """
    rng = random.Random(seed)
    plan = []
    t = warmup_s
    order: List[str] = []
    while True:
        t += rng.uniform(*gap_s)
        d = rng.uniform(*attack_s)
        if t + d > duration_s - 5.0:
            break
        if not order:
            order = list(classes)
            rng.shuffle(order)
        plan.append((order.pop(0), round(t, 3), round(d, 3)))
        t += d
    return plan


def align_to_grid(t: float, tick_s: float = 0.1) -> float:
    return math.ceil(t / tick_s) * tick_s


def safe_cleanup(topology) -> None:
    """Remove leftovers of an earlier run of THIS topology (OVS bridges, veth links, node shells).

    Not mininet.clean.cleanup() / `mn -c`: those kill every ryu-manager process (the Ryu app of
    this run must keep running) and delete /tmp/*.log."""
    from mininet.clean import killprocs, sh
    for s in topology.switches:
        subprocess.call(["ovs-vsctl", "--if-exists", "del-br", s], stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL)
    names = set(topology.node_names)
    links = sh("ip link show | egrep -o '([-_.[:alnum:]]+-eth[[:digit:]]+)'").splitlines()
    for link in links:
        if link.rsplit("-eth", 1)[0] in names:
            subprocess.call(["ip", "link", "del", link], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    killprocs("mininet:")


# ------------------------------------------------------------------- checks
def ryu_state(url: str, timeout: float = 2.0) -> Optional[Dict]:
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/dtcg/state", timeout=timeout) as r:
            return json.loads(r.read().decode())
    except Exception:
        return None


def topology_matches(state: Dict, inventory: Dict) -> Tuple[bool, str]:
    """Switches registered and LLDP links equal to the configured switch links."""
    sw = state.get("switches", {})
    missing = [s for s in inventory["switches"] if not sw.get(s, {}).get("connected")]
    if missing:
        return False, "switch(es) not registered: %s" % ",".join(missing)
    want = set()
    for l in inventory["links"]:
        want.add((l["src"], int(l["src_port"]), l["dst"], int(l["dst_port"])))
        want.add((l["dst"], int(l["dst_port"]), l["src"], int(l["src_port"])))
    got = {tuple(x) for x in state.get("links", [])}
    got = {(a, int(pa), b, int(pb)) for a, pa, b, pb in got}
    if got != want:
        return False, "topology mismatch: missing %s, unexpected %s" % (sorted(want - got)[:5], sorted(got - want)[:5])
    return True, "ok"


def initial_state_formed(telemetry_path: str, t_from: float, inventory: Dict) -> Tuple[bool, str]:
    """The collector produced messages after t_from in which every switch reported (no NaN
    TCAM utilisation): the twin can form its initial state from them."""
    if not os.path.exists(telemetry_path):
        return False, "no telemetry file %s" % telemetry_path
    n_ok = 0
    n_sw = len(inventory["switches"])
    with open(telemetry_path, "r", encoding="utf-8") as fh:
        for line in fh:
            try:
                m = json.loads(line)
            except ValueError:
                continue
            if m.get("timestamp", 0.0) < t_from:
                continue
            # rows 1..n_sw are the switches (node order controller, switches, hosts); column 10 = tcam_util
            rows = m["node_values"][1:1 + n_sw]
            if all(r[10] is not None for r in rows):
                n_ok += 1
    if n_ok < 20:
        return False, "the twin did not form its initial state (%d complete messages after warm-up start)" % n_ok
    return True, "ok"


# ---------------------------------------------------------------------- run
def main(argv=None) -> int:
    gen = GeneratorCfg()
    ap = argparse.ArgumentParser(description="DT-CATGARD testbed run")
    ap.add_argument("--topology", default="fig3_1", help="fig3_1 | scaled")
    ap.add_argument("--switches", type=int, default=None)
    ap.add_argument("--hosts", type=int, default=None)
    ap.add_argument("--duration", type=float, default=1200.0, help="run length, s (default 20 min)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log", required=True, help="scenario log (JSON lines)")
    ap.add_argument("--inventory", default=None, help="write / use this inventory JSON (must match Ryu's)")
    ap.add_argument("--controller", default="127.0.0.1:6653")
    ap.add_argument("--ryu-rest", default="http://127.0.0.1:8080")
    ap.add_argument("--telemetry", default=None, help="collector output (checks the initial twin state)")
    ap.add_argument("--warmup", type=float, default=gen.warmup_s)
    ap.add_argument("--flows-per-s", type=float, default=None)
    ap.add_argument("--mean-flow-duration", type=float, default=None)
    ap.add_argument("--register-timeout", type=float, default=60.0)
    ap.add_argument("--tcam-capacity", type=int, default=None)
    ap.add_argument("--datapath", choices=("kernel", "user"), default=None,
                    help="OVS datapath (default: $DTCG_OVS_DATAPATH or kernel; user = without the kernel module)")
    ap.add_argument("--no-link-delay", action="store_true", help="no netem delay on links (htb bandwidth only)")
    ap.add_argument("--episodes", default=None,
                    help="validation runs: a fixed plan instead of the seeded one, e.g. "
                         "'DDoS:udp_fixed,PolicyViolation:hijack' (class:kind, in this order)")
    ap.add_argument("--episode-s", type=float, default=30.0, help="with --episodes: duration of every episode")
    ap.add_argument("--gap-s", type=float, default=20.0, help="with --episodes: normal traffic before every episode")
    args = ap.parse_args(argv)
    if args.datapath:
        os.environ["DTCG_OVS_DATAPATH"] = args.datapath
    if args.no_link_delay:
        os.environ["DTCG_LINK_DELAY"] = "0"

    from mininet.log import setLogLevel
    from topo import apply_flow_limits, build_net, fix_checksum_offload, protect_controller

    setLogLevel("warning")
    topo = topology_from_args(args.topology, args.switches, args.hosts)
    cap = int(args.tcam_capacity if args.tcam_capacity is not None else gen.tcam_capacity)
    inv = build_inventory(topo, tcam_capacity=cap)
    if args.inventory:
        if os.path.exists(args.inventory):
            with open(args.inventory) as fh:
                if json.load(fh) != json.loads(json.dumps(inv)):
                    print("inventory %s differs from the configured topology" % args.inventory, file=sys.stderr)
                    return 2
        else:
            save_inventory(inv, args.inventory)
    os.makedirs(os.path.dirname(os.path.abspath(args.log)) or ".", exist_ok=True)
    scen = ScenarioLog(args.log)
    rng = random.Random(args.seed)
    (lam_lo, lam_hi), (dur_lo, dur_hi) = traffic.ranges_for(len(topo.switches), len(topo.hosts))
    lam = args.flows_per_s or rng.uniform(lam_lo, lam_hi)
    mean_dur = args.mean_flow_duration or rng.uniform(dur_lo, dur_hi)
    if args.episodes:
        plan, kinds, t = [], [], args.warmup
        for item in args.episodes.split(","):
            cls, _, kind = item.strip().partition(":")
            t += args.gap_s
            plan.append((cls, round(t, 3), round(args.episode_s, 3)))
            kinds.append(kind or None)
            t += args.episode_s
    else:
        plan = plan_run(args.duration, args.warmup, args.seed, tuple(gen.normal_gap_s), tuple(gen.attack_duration_s))
        occurrence: Dict[str, int] = {}
        kinds = []
        for cls, _, _ in plan:
            kinds.append(attacks.kind_for(cls, args.seed, occurrence.get(cls, 0)))
            occurrence[cls] = occurrence.get(cls, 0) + 1
    host_bps = min(l.capacity_bps for l in topo.links if l.type.name == "DATA" and
                   (topo.role_of(l.u).name == "HOST" or topo.role_of(l.v).name == "HOST"))
    bg = traffic.background_scale(lam, mean_dur, len(topo.hosts), host_bps)
    stop_evt = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop_evt.set())
    signal.signal(signal.SIGINT, lambda *_: stop_evt.set())

    safe_cleanup(topo)
    net, _ = build_net(topo, args.controller, cap)
    runner = None
    t_start = None
    try:
        net.build()
        net.start()
        apply_flow_limits(topo, cap)
        fix_checksum_offload(net)
        ctl = protect_controller(topo.switches)     # Packet-In rate limit, inactivity probe (ASSUMPTION)
        print("controller connection of every switch: %s" % ctl, flush=True)
        # (1) switches registered, (2) topology matches the configuration
        t_dead = time.time() + args.register_timeout
        ok, why = False, "Ryu REST API not reachable at %s" % args.ryu_rest
        while time.time() < t_dead and not stop_evt.is_set():
            st = ryu_state(args.ryu_rest)
            if st is not None:
                ok, why = topology_matches(st, inv)
                if ok:
                    break
            time.sleep(1.0)
        if not ok:
            raise Discard(why)
        # (3) warm-up on normal traffic
        t_start = align_to_grid(time.time() + 0.05)
        time.sleep(max(0.0, t_start - time.time()))
        scen.log("run_start", t=t_start, topology=topo.name, seed=args.seed, duration_s=args.duration,
                 flows_per_s=round(lam, 3), mean_flow_duration_s=round(mean_dur, 3), warmup_s=args.warmup,
                 tcam_capacity=cap, controller_connection=ctl, plan=[list(p) for p in plan],
                 attack_set=attacks.ATTACK_SET, kinds=kinds, background=bg)
        sched = traffic.make_schedule(sorted(inv["hosts"]), args.duration, lam, mean_dur, args.seed,
                                      rate_scale=bg["rate_scale"])
        workdir = os.path.join(os.path.dirname(os.path.abspath(args.log)), "traffic")
        runner = traffic.TrafficRunner(net, inv, sched, workdir)
        runner.start(t_origin=t_start, until=t_start + args.duration)
        bad_since = None
        while time.time() < t_start + args.warmup:
            if stop_evt.is_set():
                raise Discard("warm-up not completed (interrupted)")
            st = ryu_state(args.ryu_rest)
            ok_now, why = topology_matches(st, inv) if st is not None else (False, "Ryu not reachable")
            # ASSUMPTION: an LLDP link may time out for a moment under load (ryu.topology deletes it
            # and rediscovers it); only a deviation that lasts LLDP_GRACE_S discards the run
            if ok_now:
                bad_since = None
            elif bad_since is None:
                bad_since = time.time()
            elif time.time() - bad_since >= LLDP_GRACE_S:
                raise Discard("warm-up not completed: %s (for %.0f s)" % (why, time.time() - bad_since))
            if runner.alive() < len(inv["hosts"]):
                raise Discard("warm-up not completed: %d of %d traffic agents running"
                              % (runner.alive(), len(inv["hosts"])))
            time.sleep(1.0)
        if args.telemetry:
            ok, why = initial_state_formed(args.telemetry, t_start, inv)
            if not ok:
                raise Discard(why)
        scen.log("warmup_end")
        # (4) normal gaps and attack episodes
        for i, (cls, offset, dur) in enumerate(plan):
            while time.time() < t_start + offset:
                if stop_evt.wait(min(0.5, max(0.0, t_start + offset - time.time()))):
                    break
            if stop_evt.is_set():
                break
            ep = attacks.plan_episode(cls, inv, random.Random(args.seed * 1000 + i), dur, kind=kinds[i])
            attacks.run_episode(net, inv, ep, scen, seed=args.seed * 1000 + i, stop_evt=stop_evt,
                                workdir=os.path.join(os.path.dirname(os.path.abspath(args.log)), "attacks"))
        while time.time() < t_start + args.duration and not stop_evt.is_set():
            stop_evt.wait(0.5)
        scen.log("run_end", interrupted=stop_evt.is_set())
        print("run finished: %s" % args.log)
        return 0
    except Discard as exc:
        scen.log("discard", reason=str(exc))
        print("run DISCARDED: %s" % exc, file=sys.stderr)
        return 3
    finally:
        if runner is not None:
            runner.stop()
        try:
            net.stop()
        finally:
            safe_cleanup(topo)


if __name__ == "__main__":
    sys.exit(main())
