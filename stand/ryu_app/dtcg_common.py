"""Helpers shared by the Ryu application and the collector -- STANDALONE COPY.

The Ryu application runs under ryu-manager in a separate Python 3.9 venv and
must not import dt_catgard, so the few functions both sides must compute
identically (cookie layout, rule signatures, chunked UDP encoding) are copied
here from src/dt_catgard/collector/snapshot.py. tests/test_collector_stand.py
checks that the two copies give the same results; change both together.
Only the standard library is used.
"""
import hashlib
import json
import struct
import zlib

SNAPSHOT_FORMAT = "dtcg-snapshot-1"
SNAPSHOT_FORMAT_BIN = "dtcg-snapshot-2"     # flow tables as OpenFlow entries ("flows_of")

# ASSUMPTION: cookie layout of rules installed by the DT-CATGARD app (see snapshot.py)
COOKIE_MARK = 0xD7C6
KIND_BASELINE = 0x01
KIND_REACTIVE = 0x02
KIND_POLICY = 0x03
_LOW_BITS = (1 << 40) - 1
COOKIE_KIND_MASK = (0xFFFF << 48) | (0xFF << 40)


def make_cookie(kind, low=0):
    return (COOKIE_MARK << 48) | ((kind & 0xFF) << 40) | (low & _LOW_BITS)


def policy_cookie(version, index):
    return make_cookie(KIND_POLICY, ((version & 0xFFFFFF) << 16) | (index & 0xFFFF))


def policy_version_of(cookie):
    if cookie_kind(cookie) != KIND_POLICY:
        return None
    return (int(cookie) >> 16) & 0xFFFFFF


def reactive_cookie(counter, ingress):
    return make_cookie(KIND_REACTIVE, ((counter & 0xFFFFFFFF) << 1) | int(bool(ingress)))


def cookie_kind(cookie):
    cookie = int(cookie)
    if (cookie >> 48) & 0xFFFF != COOKIE_MARK:
        return None
    return (cookie >> 40) & 0xFF


def canonical_value(v):
    if isinstance(v, (list, tuple)):
        if len(v) == 2:
            return "%s/%s" % (canonical_value(v[0]), canonical_value(v[1]))
        return tuple(canonical_value(x) for x in v)
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, int):
        return v
    if isinstance(v, float):
        return int(v) if v.is_integer() else v
    if isinstance(v, str):
        s = v.strip().lower()
        return int(s) if s.isdigit() else s
    return v


def canonical_match(match):
    return {str(k): canonical_value(v) for k, v in sorted(match.items())}


def action_string(actions):
    return "+".join(str(a) for a in actions) if actions else "drop"


def rule_signature(switch, match, priority, actions):
    return json.dumps([switch, canonical_match(match), int(priority), action_string(actions)],
                      sort_keys=True, separators=(",", ":"))


def signatures_digest(signatures):
    h = hashlib.sha1()
    for s in sorted(signatures):
        h.update(s.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


WIRE_MAGIC = b"DTCG"          # chunks of zlib(JSON)
WIRE_MAGIC_RAW = b"DTCR"      # chunks of the JSON itself (collector on the same machine)
CHUNK_PAYLOAD = 60000


def encode_datagrams(snapshot_json, seq, chunk=CHUNK_PAYLOAD, compress=True):
    data = snapshot_json.encode("utf-8")
    payload = zlib.compress(data, 1) if compress else data
    magic = WIRE_MAGIC if compress else WIRE_MAGIC_RAW
    parts = [payload[i:i + chunk] for i in range(0, len(payload), chunk)] or [b""]
    if len(parts) > 0xFFFF:
        raise ValueError("snapshot too large")
    seq = int(seq) & 0xFFFFFFFF
    return [magic + struct.pack(">IHH", seq, i, len(parts)) + p for i, p in enumerate(parts)]


# ------------------------------------------------------------ inventory helpers
def host_address(index):
    """IPv4 and MAC of host number index (1-based); same scheme as collector/inventory.py."""
    hi, lo = divmod(index - 1, 250)
    ip = "10.0.%d.%d" % (hi, lo + 1)
    mac = "00:00:00:%02x:%02x:%02x" % ((index >> 16) & 0xFF, (index >> 8) & 0xFF, index & 0xFF)
    return ip, mac


def load_inventory(path):
    with open(path, "r") as fh:
        inv = json.load(fh)
    if inv.get("format") != "dtcg-inventory-1":
        raise ValueError("%s: not a dtcg-inventory-1 file" % path)
    return inv
