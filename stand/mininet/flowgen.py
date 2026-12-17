"""Per-host traffic agent of the testbed (standard library only, Python >= 3.8).

One process per Mininet host, started in the host's network namespace by
traffic.TrafficRunner. It is at the same time
  * a sink: TCP (discard), UDP (discard) and HTTP/1.1 (fixed body, keep-alive) servers;
  * a source: the host's part of the seeded flow schedule, one asyncio task per flow:
      tcp  -- one TCP connection sending at the flow's rate (token bucket) for its duration;
      udp  -- UDP datagrams at the flow's rate;
      http -- one keep-alive connection with a GET of HTTP_BODY bytes every HTTP_INTERVAL s;
      ping -- `ping -i 0.2` for the flow's duration (ICMP needs a raw socket: system ping).

Why not iperf3 / curl per flow (as first planned): an iperf3 server serves one test at a
time, and one process per flow does not scale to 50-700 new flows/s with up to 42 000
concurrent flows (table 2.4); one asyncio process per host does.

    python3 flowgen.py --bind 10.0.0.1 --schedule sched_h1.json --t0 1728374600.0 \
        --stats stats_h1.json            # source + sink, until SIGTERM or --until
    python3 flowgen.py --bind 10.0.0.1   # sink only

Schedule file: JSON list of {"start": s after t0, "duration": s, "dst": "10.0.0.3",
"kind": "tcp"|"udp"|"http"|"ping", "rate_bps": float}.
"""
import argparse
import asyncio
import json
import math
import signal
import sys
import time

TCP_PORT, UDP_PORT, HTTP_PORT = 5001, 5002, 8000
TICK_S = 0.02            # pacing granularity
SEND_EVERY_S = 0.2       # small flows send at least this often (when they have data)
CHUNK = 1448             # bytes per TCP write when the bucket allows
UDP_SIZE = 1200          # datagram payload of fast UDP flows
HTTP_BODY = 20000        # ASSUMPTION: size of the HTTP object
HTTP_INTERVAL = 1.0      # ASSUMPTION: one GET per second on a keep-alive connection
CONNECT_TIMEOUT = 3.0


class Stats(object):
    def __init__(self):
        self.started = {}
        self.failed = {}
        self.sent = {}
        self.sink = {"tcp_bytes": 0, "udp_bytes": 0, "udp_datagrams": 0, "http_requests": 0, "connections": 0}

    def add(self, d, k, v=1):
        d[k] = d.get(k, 0) + v

    def to_dict(self):
        return {"started": self.started, "failed": self.failed, "sent_bytes": self.sent, "sink": self.sink}


# --------------------------------------------------------------------- sinks
class _UdpSink(asyncio.DatagramProtocol):
    def __init__(self, stats):
        self.stats = stats

    def datagram_received(self, data, addr):
        self.stats.sink["udp_bytes"] += len(data)
        self.stats.sink["udp_datagrams"] += 1


async def _tcp_sink(reader, writer, stats):
    stats.sink["connections"] += 1
    try:
        while True:
            data = await reader.read(65536)
            if not data:
                break
            stats.sink["tcp_bytes"] += len(data)
    except (ConnectionError, OSError):
        pass
    finally:
        writer.close()


_BODY = b"x" * HTTP_BODY
_RESPONSE = (b"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: %d\r\n\r\n" % HTTP_BODY) + _BODY


async def _http_sink(reader, writer, stats):
    stats.sink["connections"] += 1
    try:
        while True:
            try:
                req = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), 30.0)
            except (asyncio.IncompleteReadError, asyncio.LimitOverrunError, asyncio.TimeoutError):
                break
            stats.sink["http_requests"] += 1
            writer.write(_RESPONSE)
            await writer.drain()
            if b"connection: close" in req.lower():
                break
    except (ConnectionError, OSError):
        pass
    finally:
        writer.close()


async def start_sinks(bind, stats, tcp_port=TCP_PORT, udp_port=UDP_PORT, http_port=HTTP_PORT):
    loop = asyncio.get_running_loop()
    servers = [
        await asyncio.start_server(lambda r, w: _tcp_sink(r, w, stats), bind, tcp_port, backlog=4096),
        await asyncio.start_server(lambda r, w: _http_sink(r, w, stats), bind, http_port, backlog=4096),
    ]
    transport, _ = await loop.create_datagram_endpoint(lambda: _UdpSink(stats), local_addr=(bind, udp_port))
    return servers, transport


# -------------------------------------------------------------------- sources
class Bucket(object):
    """Token bucket: bytes allowed by rate_bps since the start (pure, testable)."""

    def __init__(self, rate_bps, t0):
        self.rate = max(0.0, float(rate_bps)) / 8.0
        self.last = t0
        self.tokens = 0.0
        self.last_send = t0

    def take(self, now, min_bytes):
        """Bytes to send now: everything accumulated once it reaches min_bytes, or whatever is
        there (>= 1 byte) every SEND_EVERY_S."""
        self.tokens += self.rate * max(0.0, now - self.last)
        self.last = now
        n = int(self.tokens)
        if n >= min_bytes or (n >= 1 and now - self.last_send >= SEND_EVERY_S):
            self.tokens -= n
            self.last_send = now
            return n
        return 0


async def tcp_flow(f, stats, port):
    loop = asyncio.get_running_loop()
    _, writer = await asyncio.wait_for(asyncio.open_connection(f["dst"], port), CONNECT_TIMEOUT)
    end = loop.time() + f["duration"]
    b = Bucket(f["rate_bps"], loop.time())
    try:
        while loop.time() < end:
            await asyncio.sleep(TICK_S)
            n = b.take(loop.time(), CHUNK)
            if n:
                writer.write(b"\0" * n)
                await writer.drain()
                stats.add(stats.sent, "tcp", n)
    finally:
        writer.close()


async def udp_flow(f, stats, port):
    loop = asyncio.get_running_loop()
    transport, _ = await loop.create_datagram_endpoint(asyncio.DatagramProtocol, remote_addr=(f["dst"], port))
    rate_Bps = f["rate_bps"] / 8.0
    # slow flows send ~5 datagrams per second, fast ones full-size datagrams
    size = UDP_SIZE if rate_Bps >= 5 * UDP_SIZE else max(64, int(rate_Bps / 5))
    end = loop.time() + f["duration"]
    b = Bucket(f["rate_bps"], loop.time())
    try:
        while loop.time() < end:
            await asyncio.sleep(TICK_S)
            n = b.take(loop.time(), size)
            while n >= 1:
                d = min(n, size)
                transport.sendto(b"\0" * d)
                stats.add(stats.sent, "udp", d)
                n -= d
    finally:
        transport.close()


async def http_flow(f, stats, port):
    loop = asyncio.get_running_loop()
    reader, writer = await asyncio.wait_for(asyncio.open_connection(f["dst"], port), CONNECT_TIMEOUT)
    end = loop.time() + f["duration"]
    req = b"GET /index.html HTTP/1.1\r\nHost: %s\r\n\r\n" % f["dst"].encode()
    # one object per interval; the schedule's rate_bps (if any) sets the interval (scaled background)
    rate = float(f.get("rate_bps") or 0.0)
    interval = HTTP_BODY * 8.0 / rate if rate > 0 else HTTP_INTERVAL
    try:
        while loop.time() < end:
            writer.write(req)
            await writer.drain()
            head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), 5.0)
            length = 0
            for line in head.split(b"\r\n"):
                if line.lower().startswith(b"content-length:"):
                    length = int(line.split(b":", 1)[1])
            await asyncio.wait_for(reader.readexactly(length), 5.0)
            stats.add(stats.sent, "http_responses", 1)
            await asyncio.sleep(min(interval, max(0.0, end - loop.time())))
    finally:
        writer.close()


async def ping_flow(f, stats):
    from asyncio.subprocess import DEVNULL
    proc = await asyncio.create_subprocess_exec("ping", "-q", "-i", "0.2", "-w", str(max(1, int(math.ceil(f["duration"])))),
                                                f["dst"], stdout=DEVNULL, stderr=DEVNULL)
    await proc.wait()


async def run_flow(f, stats, ports):
    kind = f["kind"]
    stats.add(stats.started, kind)
    try:
        if kind == "tcp":
            await tcp_flow(f, stats, ports["tcp"])
        elif kind == "udp":
            await udp_flow(f, stats, ports["udp"])
        elif kind == "http":
            await http_flow(f, stats, ports["http"])
        elif kind == "ping":
            await ping_flow(f, stats)
        else:
            raise ValueError(kind)
    except asyncio.CancelledError:
        raise
    except Exception:
        stats.add(stats.failed, kind)


async def launcher(schedule, t0, stats, ports, stop):
    tasks = set()
    for f in sorted(schedule, key=lambda x: x["start"]):
        delay = t0 + f["start"] - time.time()
        if delay > 0:
            try:
                await asyncio.wait_for(stop.wait(), delay)
                break                       # stop requested
            except asyncio.TimeoutError:
                pass
        if stop.is_set():
            break
        t = asyncio.ensure_future(run_flow(f, stats, ports))
        tasks.add(t)
        t.add_done_callback(tasks.discard)
    await stop.wait()
    for t in list(tasks):
        t.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


async def main_async(args):
    stats = Stats()
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(sig, stop.set)
        except (NotImplementedError, RuntimeError):
            pass
    ports = {"tcp": args.tcp_port, "udp": args.udp_port, "http": args.http_port}
    servers, udp = await start_sinks(args.bind, stats, args.tcp_port, args.udp_port, args.http_port)
    if args.until:
        loop.call_later(max(0.0, args.until - time.time()), stop.set)
    try:
        if args.schedule:
            with open(args.schedule) as fh:
                schedule = json.load(fh)
            await launcher(schedule, args.t0 if args.t0 is not None else time.time(), stats, ports, stop)
        else:
            await stop.wait()
    finally:
        for s in servers:
            s.close()
        udp.close()
        if args.stats:
            with open(args.stats, "w") as fh:
                json.dump(stats.to_dict(), fh)


def main(argv=None):
    ap = argparse.ArgumentParser(description="DT-CATGARD per-host traffic agent")
    ap.add_argument("--bind", default="0.0.0.0")
    ap.add_argument("--schedule", default=None)
    ap.add_argument("--t0", type=float, default=None, help="epoch time of schedule offset 0")
    ap.add_argument("--until", type=float, default=None, help="epoch time to stop")
    ap.add_argument("--stats", default=None)
    ap.add_argument("--tcp-port", type=int, default=TCP_PORT)
    ap.add_argument("--udp-port", type=int, default=UDP_PORT)
    ap.add_argument("--http-port", type=int, default=HTTP_PORT)
    args = ap.parse_args(argv)
    asyncio.run(main_async(args))
    return 0


if __name__ == "__main__":
    sys.exit(main())
