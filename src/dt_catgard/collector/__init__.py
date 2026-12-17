"""Telemetry collector of the testbed (section 2.2 / 3.1).

The Ryu application (stand/ryu_app/dtcg_ryu.py) sends one raw statistics
snapshot per 100 ms tick over UDP; this package turns snapshots into
TelemetryMessages laid out by the feature schema (table 2.2) and records them,
together with the scenario log, for building data sets. It needs only numpy and
networkx (no Ryu, no Mininet).

Public API:
    Snapshot, SwitchStats, FlowStat, PortStat, ...   -- snapshot.py
    FeatureCollector                                 -- features.py
    UdpReceiver, TelemetryWriter, read_telemetry     -- receiver.py
    ScenarioLog, labels_for_ticks, warmup_mask       -- labels.py
    CollectorService (CLI: python -m dt_catgard.collector.service)
    build_inventory, assign_ports, host_addresses    -- inventory.py
"""
from __future__ import annotations

from .features import FeatureCollector, count_priority_conflicts, entropy_bits
from .inventory import assign_ports, build_inventory, host_addresses, load_inventory, save_inventory
from .labels import ScenarioLog, labels_for_ticks, warmup_mask
from .receiver import (SnapshotBuffer, SnapshotWriter, TelemetryWriter, UdpReceiver, message_from_dict,
                       message_to_dict, read_snapshots, read_telemetry)
from .snapshot import (ControllerStats, FlowStat, HostObs, LinkObs, PolicyState, PortStat, Snapshot,
                       SwitchStats, TableStat, rule_signature)

__all__ = [
    "FeatureCollector", "count_priority_conflicts", "entropy_bits",
    "assign_ports", "build_inventory", "host_addresses", "load_inventory", "save_inventory",
    "ScenarioLog", "labels_for_ticks", "warmup_mask",
    "SnapshotBuffer", "SnapshotWriter", "TelemetryWriter", "UdpReceiver", "message_from_dict",
    "message_to_dict", "read_snapshots", "read_telemetry",
    "ControllerStats", "FlowStat", "HostObs", "LinkObs", "PolicyState", "PortStat", "Snapshot",
    "SwitchStats", "TableStat", "rule_signature",
]
