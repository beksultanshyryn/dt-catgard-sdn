"""Mininet network built from dt_catgard.topology.Topology (fig. 3.1 or table 2.4 scales).

Runs as root on the testbed (Mininet 2.3, Open vSwitch 2.17), in the Python
environment where dt_catgard is installed (``pip install -e .``)::

    sudo -E env PYTHONPATH=src python3 stand/mininet/topo.py --topology fig3_1 \
        --export-inventory runs/inventory_fig3_1.json            # inventory only, no network
    sudo -E env PYTHONPATH=src python3 stand/mininet/topo.py --topology fig3_1 --cli

* RemoteController (Ryu) at --controller ip:port, OVSSwitch with protocols=OpenFlow13;
* TCLink with bw / delay from Link.capacity_bps / base_delay_ms (bw capped at 1000 Mbit/s,
  the maximum of Mininet's tc htb setup);
* host IPs / MACs and switch port numbers deterministic (dt_catgard.collector.inventory),
  exported as JSON for the Ryu app and the collector;
* flow-table limit per switch: ovs-vsctl Flow_Table flow_limit = tcam_capacity
  (GeneratorCfg.tcam_capacity) with overflow_policy=refuse, on both tables used by the app;
* controller connection of each switch (protect_controller): Packet-In rate limit and a
  longer inactivity probe (ASSUMPTION, see controller_protection()).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from typing import Dict, Iterable, List, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
if os.path.join(REPO, "src") not in sys.path:
    sys.path.insert(0, os.path.join(REPO, "src"))

from dt_catgard.collector.inventory import build_inventory, save_inventory, topology_from_args  # noqa: E402
from dt_catgard.config import GeneratorCfg  # noqa: E402
from dt_catgard.schema import EdgeType, Role  # noqa: E402
from dt_catgard.topology import Topology  # noqa: E402

MAX_TC_MBPS = 1000.0      # Mininet's TCLink accepts bw up to 1000 Mbit/s
N_TABLES = 2              # tables 0 (policy) and 1 (forwarding) of the Ryu app


def link_params(capacity_bps: float, delay_ms: float, max_queue: Optional[int] = None,
                with_delay: bool = True) -> Dict:
    """TCLink parameters of a data link. ASSUMPTION: bw capped at 1000 Mbit/s (Mininet tc limit);
    max_queue_size (packets) left to the tc default unless given. The delay needs the sch_netem
    kernel module; with_delay=False leaves it out (bandwidth shaping with htb only)."""
    p = {"bw": min(capacity_bps / 1e6, MAX_TC_MBPS)}
    if with_delay:
        p["delay"] = "%gms" % delay_ms
    if max_queue is not None:
        p["max_queue_size"] = int(max_queue)
    return p


def env_datapath() -> str:
    """OVS datapath: "kernel" (default, needs the openvswitch kernel module) or "user"
    (userspace netdev datapath, e.g. in a VM or container without the module)."""
    return os.environ.get("DTCG_OVS_DATAPATH", "kernel")


def env_link_delay() -> bool:
    return os.environ.get("DTCG_LINK_DELAY", "1") not in ("0", "false", "no")


def ovs_flow_limit_cmds(switch: str, limit: int, n_tables: int = N_TABLES):
    """ovs-vsctl commands that create one Flow_Table record with flow_limit / overflow_policy=refuse
    per OpenFlow table of the bridge."""
    cmds = []
    for t in range(n_tables):
        rec = "ft_%s_%d" % (switch, t)
        cmds.append(["ovs-vsctl", "--", "--id=@%s" % rec, "create", "Flow_Table", "flow_limit=%d" % limit,
                     "overflow_policy=refuse", "name=%s_t%d" % (switch, t),
                     "--", "set", "Bridge", switch, "flow_tables:%d=@%s" % (t, rec)])
    return cmds


def build_net(topology: Topology, controller: str = "127.0.0.1:6653", tcam_capacity: Optional[int] = None,
              max_queue: Optional[int] = None, datapath: Optional[str] = None, link_delay: Optional[bool] = None):
    """Create (not start) the Mininet network; returns (net, inventory).

    datapath / link_delay default to the environment (DTCG_OVS_DATAPATH, DTCG_LINK_DELAY)."""
    datapath = datapath or env_datapath()
    link_delay = env_link_delay() if link_delay is None else link_delay
    from mininet.link import TCLink
    from mininet.net import Mininet
    from mininet.node import OVSSwitch, RemoteController

    cap = int(tcam_capacity if tcam_capacity is not None else GeneratorCfg().tcam_capacity)
    inv = build_inventory(topology, tcam_capacity=cap)
    c_ip, _, c_port = controller.rpartition(":")
    net = Mininet(controller=None, switch=OVSSwitch, link=TCLink, autoSetMacs=False, autoStaticArp=False,
                  build=False)
    net.addController("c0", controller=RemoteController, ip=c_ip or "127.0.0.1", port=int(c_port))
    for s in topology.switches:
        net.addSwitch(s, dpid="%016x" % inv["switches"][s]["dpid"], protocols="OpenFlow13", failMode="secure",
                      datapath=datapath)
    for h in topology.hosts:
        hi = inv["hosts"][h]
        net.addHost(h, ip="%s/16" % hi["ip"], mac=hi["mac"])
    # links in topology order; ports set explicitly so that they match the inventory
    for link in topology.links:
        if link.type is not EdgeType.DATA:
            continue          # control channel = management network of the controller
        params = link_params(link.capacity_bps, link.base_delay_ms, max_queue, with_delay=link_delay)
        ports = {}
        for a, b in ((link.u, link.v), (link.v, link.u)):
            if topology.role_of(a) is Role.SWITCH:
                ports[a] = int({v: k for k, v in inv["switches"][a]["ports"].items()}[b])
            else:
                ports[a] = 0                  # host interface h-eth0
        net.addLink(link.u, link.v, port1=ports[link.u], port2=ports[link.v], **params)
    return net, inv


def apply_flow_limits(topology: Topology, limit: int, run=subprocess.check_call) -> None:
    for s in topology.switches:
        for cmd in ovs_flow_limit_cmds(s, limit):
            run(cmd)


def _env_int(name: str, default: int) -> int:
    v = os.environ.get(name, "").strip()
    try:
        return int(v) if v else default
    except ValueError:
        return default


def controller_protection() -> Dict[str, int]:
    """Settings of each switch's connection to the controller (table Controller of
    ovs-vswitchd.conf.db(5)); 0 switches a setting off.

    ASSUMPTION (operational setting of the testbed, not taken from the dissertation):
      * rate_limit (DTCG_PIN_RATE_LIMIT, default 500): a switch sends at most 500 Packet-In/s to
        the controller (OVS controller_rate_limit). Above that OVS queues Packet-Ins per ingress
        port, at most burst_limit (DTCG_PIN_BURST_LIMIT, default 125 = OVS's own default of
        rate / 4) shared fairly between the ports, and drops the rest. The background traffic
        needs well under 100 Packet-In/s per switch.
      * inactivity_probe_ms (DTCG_INACTIVITY_PROBE_MS, default 30000 instead of OVS's 5000): how
        long the switch waits for a message from a busy controller before it probes and, after as
        long again, drops the connection.
    Why: with reactive 5-tuple forwarding every packet of a SYN flood or a flow-table saturation
    attack (thousands per second) is a Packet-In; on the first testbed series the single-threaded
    Ryu app fell behind, 23 % of its snapshots came later than the twin's deadline and OVS dropped
    the controller connection several times per run."""
    return {"rate_limit": _env_int("DTCG_PIN_RATE_LIMIT", 500),
            "burst_limit": _env_int("DTCG_PIN_BURST_LIMIT", 125),
            "inactivity_probe_ms": _env_int("DTCG_INACTIVITY_PROBE_MS", 30000)}


def controller_settings(rate_limit: int, burst_limit: int, inactivity_probe_ms: int) -> List[str]:
    """column=value arguments of `ovs-vsctl set Controller` (OVS minimums: rate 100, burst 25)."""
    kv = []
    if inactivity_probe_ms > 0:
        kv.append("inactivity_probe=%d" % max(1000, inactivity_probe_ms))
    if rate_limit > 0:
        kv.append("controller_rate_limit=%d" % max(100, rate_limit))
        if burst_limit > 0:
            kv.append("controller_burst_limit=%d" % max(25, burst_limit))
    return kv


def protect_controller(switches: Iterable[str], settings: Optional[Dict[str, int]] = None,
                       check_output=subprocess.check_output, run=subprocess.check_call) -> Dict[str, int]:
    """Apply controller_protection() to the Controller record(s) of every bridge; returns the
    settings applied. Changing these columns does not drop an established connection."""
    settings = dict(settings or controller_protection())
    kv = controller_settings(settings["rate_limit"], settings["burst_limit"], settings["inactivity_probe_ms"])
    if not kv:
        return settings
    for s in switches:
        out = check_output(["ovs-vsctl", "get", "Bridge", s, "controller"])
        out = out.decode() if isinstance(out, bytes) else str(out)
        uuids = [u.strip() for u in out.strip().strip("[]").split(",") if u.strip()]
        if not uuids:
            raise RuntimeError("bridge %s has no controller record" % s)
        for u in uuids:
            run(["ovs-vsctl", "set", "Controller", u] + kv)
    return settings


def fix_checksum_offload(net, datapath: Optional[str] = None) -> None:
    """With the userspace datapath, switch off TX checksum offload on the host interfaces.

    A host's kernel leaves TCP / UDP checksums to the veth "hardware"; the kernel datapath
    passes that on, the userspace (netdev) datapath of OVS does not, and the receiving host
    drops every TCP segment and UDP datagram with a bad checksum (ping still works: ICMP
    checksums are computed in software). Found on the development testbed: with offload on,
    all background TCP / HTTP flows failed and no UDP datagram arrived."""
    if (datapath or env_datapath()) != "user":
        return
    for h in net.hosts:
        for intf in h.intfList():
            if intf.name != "lo":
                h.cmd("ethtool -K %s tx off >/dev/null 2>&1" % intf.name)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="DT-CATGARD Mininet topology")
    ap.add_argument("--topology", default="fig3_1", help="fig3_1 | scaled")
    ap.add_argument("--switches", type=int, default=None)
    ap.add_argument("--hosts", type=int, default=None)
    ap.add_argument("--controller", default="127.0.0.1:6653")
    ap.add_argument("--tcam-capacity", type=int, default=None)
    ap.add_argument("--export-inventory", default=None, help="write the inventory JSON")
    ap.add_argument("--cli", action="store_true", help="start the network and open the Mininet CLI")
    ap.add_argument("--datapath", choices=("kernel", "user"), default=None,
                    help="OVS datapath (default: $DTCG_OVS_DATAPATH or kernel)")
    ap.add_argument("--no-link-delay", action="store_true", help="no netem delay on links (htb bandwidth only)")
    args = ap.parse_args(argv)
    if args.datapath:
        os.environ["DTCG_OVS_DATAPATH"] = args.datapath
    if args.no_link_delay:
        os.environ["DTCG_LINK_DELAY"] = "0"
    topo = topology_from_args(args.topology, args.switches, args.hosts)
    cap = int(args.tcam_capacity if args.tcam_capacity is not None else GeneratorCfg().tcam_capacity)
    inv = build_inventory(topo, tcam_capacity=cap)
    if args.export_inventory:
        os.makedirs(os.path.dirname(os.path.abspath(args.export_inventory)), exist_ok=True)
        save_inventory(inv, args.export_inventory)
        print("inventory written to %s (%d switches, %d hosts)" % (args.export_inventory, len(inv["switches"]),
                                                                  len(inv["hosts"])))
    if args.cli:
        from mininet.cli import CLI
        from mininet.log import setLogLevel
        setLogLevel("info")
        net, _ = build_net(topo, args.controller, cap)
        net.build()
        net.start()
        apply_flow_limits(topo, cap)
        fix_checksum_offload(net)
        print("controller connection: %s" % protect_controller(topo.switches))
        try:
            CLI(net)
        finally:
            net.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
