"""Normal background traffic on the Mininet testbed (table 2.4).

Flows arrive as a Poisson process with rate λ flows/s between random host pairs;
flow durations are lognormal with the configured mean (table 2.4: 5-30 s at the
smallest scale, 5-60 s at the larger ones). A flow is one of
  * tcp  -- a TCP connection carrying a rate-limited bulk transfer,
  * udp  -- a constant-bit-rate UDP stream,
  * http -- a keep-alive HTTP connection with one GET per second,
  * ping -- ICMP echo every 0.2 s.
The schedule is a pure function of the seed (``make_schedule``). It is executed by
one traffic agent per host (flowgen.py: asyncio sources and TCP / UDP / HTTP sinks)
rather than one process per flow, so that 50-700 new flows/s and tens of thousands
of concurrent flows are feasible. iperf3 / curl remain available for manual checks
(``command_for``) but are not used by the scenario.

ASSUMPTION: the mix of flow kinds, per-flow rates and the lognormal sigma are not
given in the dissertation (DEFAULT_MIX, RATE_RANGE_MBPS, sigma = 0.8).
"""
from __future__ import annotations

import json
import math
import os
import random
import subprocess
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
FLOWGEN = os.path.join(HERE, "flowgen.py")

# table 2.4 by scale (switches, hosts): (flows/s range, mean flow duration range in s)
TABLE_2_4 = {
    (3, 6): ((50.0, 100.0), (5.0, 30.0)),      # fig. 3.1: ASSUMPTION -- smallest range of table 2.4
    (10, 50): ((50.0, 100.0), (5.0, 30.0)),
    (25, 150): ((100.0, 300.0), (5.0, 60.0)),  # ASSUMPTION: intermediate scales interpolate the ranges
    (50, 300): ((200.0, 500.0), (5.0, 60.0)),
    (100, 600): ((300.0, 700.0), (5.0, 60.0)),
}

# share of flow kinds in normal traffic and per-flow rates (log-uniform)
DEFAULT_MIX = (("tcp", 0.35), ("udp", 0.15), ("http", 0.35), ("ping", 0.15))
RATE_RANGE_MBPS = (0.05, 2.0)
HTTP_PORT = 8000
HTTP_OBJECT_BYTES = 20000      # flowgen.py HTTP_BODY: one GET per HTTP_INTERVAL_S on a keep-alive connection
HTTP_INTERVAL_S = 1.0
# The background must not congest the network by itself: the expected mean load of a host's access link
# (offered by its flows as source) is kept at or below this share of the link capacity; above it the
# bitrates of all TCP / UDP / HTTP flows of the run are scaled down by one factor (flows per second and
# durations stay as table 2.4 gives them, so do the rules and Packet-Ins they cause).
HOST_LOAD_CAP = 0.5


def mean_flow_bitrate_bps(mix=DEFAULT_MIX, rate_range=RATE_RANGE_MBPS) -> float:
    """Mean bitrate of a background flow: log-uniform TCP / UDP rates, HTTP objects, ping ~0."""
    lo, hi = rate_range
    logu_mean = (hi - lo) / math.log(hi / lo) * 1e6
    w = dict(mix)
    return (w.get("tcp", 0) + w.get("udp", 0)) * logu_mean + w.get("http", 0) * HTTP_OBJECT_BYTES * 8 / HTTP_INTERVAL_S


def background_scale(flows_per_s: float, mean_duration_s: float, n_hosts: int, host_bps: float,
                     cap: float = HOST_LOAD_CAP, mix=DEFAULT_MIX) -> Dict[str, float]:
    """Factor for the bitrates of the run's flows so that the expected mean host-link load
    (concurrent flows lambda * D times the mean flow bitrate, spread over the hosts) is at most cap * C."""
    load = flows_per_s * mean_duration_s * mean_flow_bitrate_bps(mix) / max(1, n_hosts)
    scale = min(1.0, cap * host_bps / load) if load > 0 else 1.0
    return {"rate_scale": round(scale, 4), "expected_host_load_mbps": round(load / 1e6, 2),
            "host_load_cap": cap, "host_link_mbps": round(host_bps / 1e6, 1)}


@dataclass
class FlowSpec:
    start: float            # seconds after the start of the traffic
    duration: float
    src: str
    dst: str
    kind: str               # "tcp" | "udp" | "http" | "ping"
    rate_mbps: float = 0.0  # tcp / udp target rate


def ranges_for(n_switches: int, n_hosts: int) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    if (n_switches, n_hosts) in TABLE_2_4:
        return TABLE_2_4[(n_switches, n_hosts)]
    key = min(TABLE_2_4, key=lambda k: abs(k[1] - n_hosts))
    return TABLE_2_4[key]


def lognormal_with_mean(rng: random.Random, mean: float, sigma: float = 0.8) -> float:
    """Lognormal sample with the given mean (mu = ln(mean) - sigma^2 / 2)."""
    return rng.lognormvariate(math.log(mean) - sigma * sigma / 2.0, sigma)


def make_schedule(hosts: Sequence[str], duration_s: float, flows_per_s: float, mean_duration_s: float,
                  seed: int, mix=DEFAULT_MIX, sigma: float = 0.8, t0: float = 0.0,
                  max_duration_s: float = 600.0, rate_scale: float = 1.0) -> List[FlowSpec]:
    """Poisson arrivals over [t0, t0 + duration_s); every flow between a random ordered host pair.
    rate_scale multiplies the bitrate of every TCP / UDP / HTTP flow (background_scale); the random
    draws are the same for every scale."""
    rng = random.Random(seed)
    kinds = [k for k, _ in mix]
    weights = [w for _, w in mix]
    hosts = list(hosts)
    out: List[FlowSpec] = []
    t = t0
    while True:
        t += rng.expovariate(flows_per_s)
        if t >= t0 + duration_s:
            break
        src, dst = rng.sample(hosts, 2)
        kind = rng.choices(kinds, weights)[0]
        dur = min(max_duration_s, max(0.5, lognormal_with_mean(rng, mean_duration_s, sigma)))
        rate = 0.0
        if kind in ("tcp", "udp"):
            rate = math.exp(rng.uniform(math.log(RATE_RANGE_MBPS[0]), math.log(RATE_RANGE_MBPS[1]))) * rate_scale
        elif kind == "http":
            rate = HTTP_OBJECT_BYTES * 8 / HTTP_INTERVAL_S / 1e6 * rate_scale
        out.append(FlowSpec(round(t, 6), round(dur, 3), src, dst, kind, round(rate, 4)))
    return out


def per_host_schedules(schedule: Sequence[FlowSpec], inventory: Dict) -> Dict[str, List[Dict]]:
    """Split a schedule into the per-source-host files read by flowgen.py."""
    out: Dict[str, List[Dict]] = {h: [] for h in inventory["hosts"]}
    for f in schedule:
        out[f.src].append({"start": f.start, "duration": f.duration, "dst": inventory["hosts"][f.dst]["ip"],
                           "kind": f.kind, "rate_bps": f.rate_mbps * 1e6})
    return out


def command_for(flow: FlowSpec, dst_ip: str) -> str:
    """Equivalent single-flow command with standard tools (manual checks only)."""
    d = max(1, int(math.ceil(flow.duration)))
    if flow.kind == "tcp":
        return "iperf3 -c %s -t %d -b %.3fM" % (dst_ip, d, flow.rate_mbps)
    if flow.kind == "udp":
        return "iperf3 -c %s -u -t %d -b %.3fM" % (dst_ip, d, flow.rate_mbps)
    if flow.kind == "http":
        return "curl -s -o /dev/null http://%s:%d/index.html" % (dst_ip, HTTP_PORT)
    if flow.kind == "ping":
        return "ping -q -i 0.2 -w %d %s" % (d, dst_ip)
    raise ValueError(flow.kind)


class TrafficRunner:
    """Runs one flowgen.py agent per Mininet host (``net.get(name).popen``)."""

    def __init__(self, net, inventory: Dict, schedule: List[FlowSpec], workdir: str, log=print,
                 python: str = sys.executable):
        self.net = net
        self.inv = inventory
        self.schedule = schedule
        self.workdir = workdir
        self.log = log
        self.python = python
        self.procs: Dict[str, subprocess.Popen] = {}

    def start(self, t_origin: float, until: Optional[float] = None) -> None:
        os.makedirs(self.workdir, exist_ok=True)
        for h, flows in per_host_schedules(self.schedule, self.inv).items():
            path = os.path.join(self.workdir, "sched_%s.json" % h)
            with open(path, "w") as fh:
                json.dump(flows, fh)
            cmd = [self.python, FLOWGEN, "--bind", self.inv["hosts"][h]["ip"], "--schedule", path,
                   "--t0", "%.6f" % t_origin, "--stats", os.path.join(self.workdir, "stats_%s.json" % h)]
            if until is not None:
                cmd += ["--until", "%.6f" % until]
            log = open(os.path.join(self.workdir, "flowgen_%s.log" % h), "w")
            self.procs[h] = self.net.get(h).popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        self.log("traffic: %d flows on %d hosts (schedule in %s)" % (len(self.schedule), len(self.procs),
                                                                     self.workdir))

    def alive(self) -> int:
        return sum(1 for p in self.procs.values() if p.poll() is None)

    def stop(self, timeout: float = 5.0) -> None:
        for p in self.procs.values():
            if p.poll() is None:
                try:
                    p.terminate()
                except OSError:
                    pass
        for p in self.procs.values():
            try:
                p.wait(timeout=timeout)
            except Exception:
                try:
                    p.kill()
                except OSError:
                    pass
        self.procs = {}
