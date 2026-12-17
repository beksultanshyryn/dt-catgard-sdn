"""Receiving snapshots from the Ryu application and recording runs.

* ``UdpReceiver``: non-blocking UDP socket with a bounded buffer. A snapshot
  arrives as one plain JSON datagram or as zlib-compressed chunks
  (snapshot.encode_datagrams); it is stamped with ``received_at`` when its last
  chunk arrives. The
  buffer is drained in sequence order, duplicates are dropped, and a datagram
  that arrives after a later sequence number was released is still delivered
  (flagged late): ordering and freshness decisions belong to the twin.
* ``SnapshotWriter`` / ``read_snapshots``: raw snapshots as JSON lines
  (``{"received_at": ..., "snapshot": {...}}``) for replaying a run; a file name ending
  with .gz is written / read gzip-compressed.
* ``TelemetryWriter`` / ``read_telemetry``: TelemetryMessages as JSON lines with
  null for NaN -- the format read by ``dt_catgard.data.stand.read_messages``.
"""
from __future__ import annotations

import gzip
import heapq
import json
import math
import queue
import select
import socket
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Iterable, Iterator, List, Optional, Tuple

import numpy as np

from ..schema import SCHEMA_VERSION
from ..telemetry import TelemetryMessage
from .snapshot import Reassembler, Snapshot

MAX_DATAGRAM = 65535


@dataclass(order=True)
class Received:
    seq: int
    received_at: float = field(compare=False)
    snapshot: Snapshot = field(compare=False)
    late: bool = field(default=False, compare=False)
    text: Optional[str] = field(default=None, compare=False)     # the JSON as received (raw recording)


@dataclass
class ReceiverStats:
    datagrams: int = 0
    decoded: int = 0
    bad: int = 0
    duplicates: int = 0
    dropped_overflow: int = 0
    late: int = 0


class SnapshotBuffer:
    """Bounded reorder buffer keyed by snapshot seq (pure Python, used by UdpReceiver).

    ``push`` stores a snapshot unless its seq was already seen (duplicate) or the buffer is
    full (the oldest entry is dropped). ``pop_ready(now)`` releases snapshots in seq order:
    every buffered snapshot whose predecessor arrived, plus any snapshot that has waited at
    least ``hold_s`` (a gap is not waited for longer than that).
    """

    def __init__(self, capacity: int = 256, hold_s: float = 0.02, seen_window: int = 4096):
        self.capacity = int(capacity)
        self.hold_s = float(hold_s)
        self.seen_window = int(seen_window)
        self.heap: List[Received] = []
        self.seen: set = set()
        self.seen_order: List[int] = []
        self.next_seq: Optional[int] = None
        self.stats = ReceiverStats()

    def push(self, snap: Snapshot, received_at: float, text: Optional[str] = None) -> bool:
        if snap.seq in self.seen:
            self.stats.duplicates += 1
            return False
        self.seen.add(snap.seq)
        self.seen_order.append(snap.seq)
        if len(self.seen_order) > self.seen_window:
            old = self.seen_order.pop(0)
            self.seen.discard(old)
        late = self.next_seq is not None and snap.seq < self.next_seq
        if late:
            self.stats.late += 1
        heapq.heappush(self.heap, Received(snap.seq, received_at, snap, late, text))
        if len(self.heap) > self.capacity:
            heapq.heappop(self.heap)          # drop the oldest seq
            self.stats.dropped_overflow += 1
        return True

    def pop_ready(self, now: float, flush: bool = False) -> List[Received]:
        out: List[Received] = []
        while self.heap:
            head = self.heap[0]
            in_order = self.next_seq is None or head.seq <= self.next_seq
            waited = now - head.received_at >= self.hold_s
            if not (in_order or waited or flush):
                break
            heapq.heappop(self.heap)
            out.append(head)
            if self.next_seq is None or head.seq >= self.next_seq:
                self.next_seq = head.seq + 1
        return out

    def __len__(self) -> int:
        return len(self.heap)


class UdpReceiver:
    """Non-blocking UDP receiver of Ryu snapshots."""

    def __init__(self, host: str = "0.0.0.0", port: int = 9500, capacity: int = 256, hold_s: float = 0.02,
                 clock: Callable[[], float] = time.time, sock: Optional[socket.socket] = None,
                 raw_flows: bool = False):
        self.clock = clock
        self.raw_flows = raw_flows          # flow tables as compact rows (Snapshot.from_dict)
        self.buffer = SnapshotBuffer(capacity=capacity, hold_s=hold_s)
        self.reassembler = Reassembler()
        if sock is None:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 8 * 1024 * 1024)
            except OSError:
                pass
            sock.bind((host, int(port)))
        sock.setblocking(False)
        self.sock = sock

    @property
    def stats(self) -> ReceiverStats:
        return self.buffer.stats

    @property
    def address(self) -> Tuple[str, int]:
        return self.sock.getsockname()

    def feed(self, datagram: bytes, received_at: Optional[float] = None) -> Optional[Snapshot]:
        """Decode one datagram into the buffer (also used directly by tests).

        Returns the snapshot when the datagram completed one, otherwise None."""
        st = self.buffer.stats
        st.datagrams += 1
        t = self.clock() if received_at is None else received_at
        try:
            text = self.reassembler.feed(datagram)
            if text is None:
                return None
            snap = Snapshot.from_json(text, self.raw_flows)
        except Exception:  # malformed datagram or chunk: count and ignore
            st.bad += 1
            return None
        st.decoded += 1
        self.buffer.push(snap, t, text)
        return snap

    def poll(self, timeout: float = 0.0) -> List[Received]:
        """Read all pending datagrams (waiting at most ``timeout`` for the first) and
        return the snapshots that are ready, in sequence order."""
        if timeout > 0:
            select.select([self.sock], [], [], timeout)
        while True:
            try:
                data, _ = self.sock.recvfrom(MAX_DATAGRAM)
            except (BlockingIOError, InterruptedError):
                break
            except OSError:
                break
            self.feed(data)
        return self.buffer.pop_ready(self.clock())

    def flush(self) -> List[Received]:
        return self.buffer.pop_ready(self.clock(), flush=True)

    def close(self) -> None:
        self.sock.close()


# ------------------------------------------------------------- JSON lines I/O
def _nan_to_none(a: np.ndarray) -> list:
    return [[None if (v is None or (isinstance(v, float) and not math.isfinite(v))) else float(v)
             for v in row] for row in np.asarray(a, dtype=float).tolist()]


def message_to_dict(m: TelemetryMessage) -> dict:
    return dict(seq=int(m.seq), tick=int(m.tick), timestamp=float(m.timestamp), received_at=float(m.received_at),
                node_values=_nan_to_none(m.node_values), edge_values=_nan_to_none(m.edge_values),
                schema_version=m.schema_version, topology_version=int(m.topology_version),
                meta=_jsonable(m.meta))


def message_from_dict(d: dict) -> TelemetryMessage:
    nv = np.array([[np.nan if v is None else v for v in row] for row in d["node_values"]], dtype=float)
    ev = np.array([[np.nan if v is None else v for v in row] for row in d["edge_values"]], dtype=float)
    return TelemetryMessage(seq=int(d["seq"]), tick=int(d["tick"]), timestamp=float(d["timestamp"]),
                            received_at=float(d["received_at"]), node_values=nv, edge_values=ev,
                            schema_version=d.get("schema_version", SCHEMA_VERSION),
                            topology_version=int(d.get("topology_version", 0)), meta=d.get("meta") or {})


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, (np.floating, np.integer)):
        return _jsonable(x.item())
    return x


def _open_text(path: str, mode: str):
    """Text file, gzip-compressed when the name ends with .gz (fast level: raw snapshots of a
    20-minute run are gigabytes as plain JSON and compress about tenfold)."""
    if str(path).endswith(".gz"):
        return gzip.open(path, mode + "t", encoding="utf-8", compresslevel=1)
    return open(path, mode, encoding="utf-8")


class _JsonLinesWriter:
    def __init__(self, path: str, append: bool = False, flush_every: int = 10):
        self.fh = _open_text(path, "a" if append else "w")
        self.flush_every = max(1, int(flush_every))
        self.n = 0

    def _write(self, obj: dict) -> None:
        self.fh.write(json.dumps(obj, separators=(",", ":"), allow_nan=False) + "\n")
        self.n += 1
        if self.n % self.flush_every == 0:
            self.fh.flush()

    def close(self) -> None:
        self.fh.flush()
        self.fh.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class TelemetryWriter(_JsonLinesWriter):
    def write(self, m: TelemetryMessage) -> None:
        self._write(message_to_dict(m))


class SnapshotWriter(_JsonLinesWriter):
    """Raw snapshots as JSON lines. ``background=True``: lines given with their text are written
    (and gzip-compressed) by a separate thread, so the collector loop does not wait for the
    compression (zlib releases the GIL); an error of that thread is raised by the next ``write`` or by
    ``close``. The file is the same as with a synchronous writer."""

    def __init__(self, path: str, append: bool = False, flush_every: int = 10, background: bool = False):
        super().__init__(path, append=append, flush_every=flush_every)
        self._queue: Optional[queue.Queue] = None
        self._error: Optional[BaseException] = None
        if background:
            self._queue = queue.Queue()
            self._thread = threading.Thread(target=self._run, name="dtcg-raw-writer", daemon=True)
            self._thread.start()

    def write(self, snap: Snapshot, received_at: float, text: Optional[str] = None) -> None:
        """One line {"received_at": ..., "snapshot": {...}}. With ``text`` (the snapshot JSON as
        received) the line is written without re-serialising the parsed snapshot, which for
        thousands of flows costs tens of milliseconds."""
        if self._error is not None:
            raise self._error
        if text is None:
            self._drain()
            self._write({"received_at": float(received_at), "snapshot": snap.to_dict()})
            return
        if self._queue is not None:
            self._queue.put((float(received_at), text))
            return
        self._write_text(float(received_at), text)

    def _write_text(self, received_at: float, text: str) -> None:
        self.fh.write('{"received_at":%s,"snapshot":%s}\n' % (repr(received_at), text.strip()))
        self.n += 1
        if self.n % self.flush_every == 0:
            self.fh.flush()

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            try:
                if item is None:
                    return
                if self._error is None:
                    self._write_text(*item)
            except BaseException as exc:      # reported to the collector thread
                self._error = exc
            finally:
                self._queue.task_done()

    def _drain(self) -> None:
        if self._queue is not None:
            self._queue.join()
            if self._error is not None:
                raise self._error

    def close(self) -> None:
        if self._queue is not None:
            self._queue.put(None)
            self._thread.join()
            self._queue = None
        super().close()
        if self._error is not None:
            raise self._error


def read_telemetry(path: str) -> List[TelemetryMessage]:
    with _open_text(path, "r") as fh:
        return [message_from_dict(json.loads(l)) for l in fh if l.strip()]


def read_snapshots(path: str) -> Iterator[Tuple[float, Snapshot]]:
    with _open_text(path, "r") as fh:
        for line in fh:
            if line.strip():
                d = json.loads(line)
                yield float(d["received_at"]), Snapshot.from_dict(d["snapshot"])


def iter_ordered(items: Iterable[Tuple[float, Snapshot]], hold_s: float = 0.02) -> Iterator[Received]:
    """Replay recorded (received_at, snapshot) pairs through the same reorder buffer."""
    buf = SnapshotBuffer(hold_s=hold_s)
    for t, snap in items:
        buf.push(snap, t)
        yield from buf.pop_ready(t)
    yield from buf.pop_ready(float("inf"), flush=True)
