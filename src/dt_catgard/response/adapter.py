"""Controller adapters: how a selected policy reaches the network (section 2.5).

The policy version is recorded BEFORE its rules are installed, so a failure in
the middle of an installation can always be rolled back to the last safe
version. Two implementations:

  * DryRunAdapter — in-memory log; used by simulations and tests;
  * RyuRestAdapter — the testbed's Ryu application over HTTP (urllib):
        POST {base}/dtcg/policy    {"version": int, "rules": [rule, ...]}
        POST {base}/dtcg/rollback  {"version": int}
        GET  {base}/dtcg/state
    with rule = {"switch", "match", "action", "priority", "rate_limit_pps",
    "idle_timeout", "hard_timeout", "cookie"} (see rules.rule_to_json).
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol, Sequence, runtime_checkable

from .context import Rule
from .rules import rule_to_json


class AdapterError(RuntimeError):
    """The controller did not accept a request."""


@runtime_checkable
class ControllerAdapter(Protocol):
    """What the response engine needs from a controller."""

    @property
    def current_version(self) -> int: ...

    def install(self, rules: Sequence[Rule], version: int) -> None: ...

    def rollback(self, to_version: int) -> None: ...


@dataclass
class _Entry:
    time: float
    op: str                    # "record" | "install" | "rollback"
    version: int
    rules: List[Dict[str, Any]] = field(default_factory=list)


class DryRunAdapter:
    """In-memory controller: records versions and rule sets, touches no network."""

    def __init__(self, initial_version: int = 0):
        self._version = initial_version
        self.versions: Dict[int, List[Dict[str, Any]]] = {initial_version: []}
        self.status: Dict[int, str] = {initial_version: "installed"}
        self.log: List[_Entry] = []
        self.fail_install = False          # tests: simulate a failure after the version was recorded

    @property
    def current_version(self) -> int:
        return self._version

    def install(self, rules: Sequence[Rule], version: int) -> None:
        # contract of the stand's Ryu app (stand/ryu_app/dtcg_ryu.py, install_policy / rollback): a version
        # number freed by a rollback may be used again (the engine numbers versions current + 1), a new
        # version must be newer than the one in force
        if version in self.versions and self.status.get(version) != "rolled_back":
            raise AdapterError(f"version {version} already exists")
        if version <= self._version:
            raise AdapterError(f"version {version} is not newer than the current version {self._version}")
        payload = [rule_to_json(r) for r in rules]
        self.versions[version] = payload                    # the version is recorded first
        self.status[version] = "recorded"
        self.log.append(_Entry(time.time(), "record", version, payload))
        if self.fail_install:
            raise AdapterError("simulated installation failure")
        self._version = version
        self.status[version] = "installed"
        self.log.append(_Entry(time.time(), "install", version, payload))

    def rollback(self, to_version: int) -> None:
        if to_version not in self.versions:
            raise AdapterError(f"unknown version {to_version}")
        for v in self.versions:
            if v > to_version:
                self.status[v] = "rolled_back"
        self._version = to_version
        self.log.append(_Entry(time.time(), "rollback", to_version, self.versions[to_version]))

    def installed_rules(self) -> List[Dict[str, Any]]:
        return list(self.versions[self._version])


class RyuRestAdapter:
    """Adapter for the testbed's Ryu application (contract in the module docstring)."""

    def __init__(self, base_url: str, timeout_s: float = 2.0):
        self.base = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self._version: Optional[int] = None

    def _request(self, method: str, path: str, body: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        data = None if body is None else json.dumps(body).encode("utf-8")
        req = urllib.request.Request(self.base + path, data=data, method=method,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                raw = resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:        # the controller's reason is in the body
            try:
                detail = exc.read().decode("utf-8", "replace").strip()
            except Exception:                         # noqa: BLE001
                detail = ""
            raise AdapterError(f"{method} {path}: HTTP {exc.code}{': ' + detail if detail else ''}") from exc
        except (urllib.error.URLError, OSError) as exc:
            raise AdapterError(f"{method} {path}: {exc}") from exc
        return json.loads(raw) if raw.strip() else {}

    def state(self) -> Dict[str, Any]:
        return self._request("GET", "/dtcg/state")

    @property
    def current_version(self) -> int:
        if self._version is None:
            self._version = int(self.state().get("version", 0))
        return self._version

    def install(self, rules: Sequence[Rule], version: int) -> None:
        # the Ryu app records the version before it sends any Flow-Mod (contract of /dtcg/policy)
        self._request("POST", "/dtcg/policy", {"version": int(version), "rules": [rule_to_json(r) for r in rules]})
        self._version = int(version)

    def rollback(self, to_version: int) -> None:
        self._request("POST", "/dtcg/rollback", {"version": int(to_version)})
        self._version = int(to_version)
