"""Message logs for Prism at scale. One interface, three backends:

* ``FileLog``      Kafka semantics on a shared directory, no server: topics split into partitions by key hash,
                   append-only segments, consumer groups with committed offsets (at-least-once). Good for one
                   machine or a shared filesystem.
* ``RedisStreams`` a real distributed log: one Redis stream per partition, consumer groups, acknowledgements, and
                   reclaiming of messages a crashed worker took but never acknowledged (XAUTOCLAIM). Speaks the Redis
                   protocol directly, so it needs no client library.
* ``KafkaLog``     the same interface over Apache Kafka through kafka-python (optional; imported only when used).

``open_bus("file:///path" | "redis://host:port" | "kafka://host:port")`` picks one.
"""
from __future__ import annotations

import fcntl
import json
import os
import socket
import time
import zlib
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Record:
    topic: str
    partition: int
    key: str
    value: dict
    ref: object = None              # backend handle used by commit()


def partition_of(key: str, n: int) -> int:
    return zlib.crc32(key.encode()) % n


# --------------------------------------------------------------------------- file log
class FileLog:
    def __init__(self, root: str, partitions: int = 8):
        self.root, self.P = Path(root), partitions
        self.root.mkdir(parents=True, exist_ok=True)

    def _seg(self, topic, p):
        d = self.root / "topics" / topic
        d.mkdir(parents=True, exist_ok=True)
        return d / f"{p}.log"

    def produce(self, topic: str, key: str, value: dict) -> None:
        line = (json.dumps({"k": key, "v": value}, separators=(",", ":")) + "\n").encode()
        with open(self._seg(topic, partition_of(key, self.P)), "ab") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            f.write(line)
            f.flush()
            fcntl.flock(f, fcntl.LOCK_UN)

    def consumer(self, group: str, topic: str, member: int = 0, members: int = 1) -> "FileConsumer":
        return FileConsumer(self, group, topic, [p for p in range(self.P) if p % members == member])

    def lag(self, group: str, topic: str) -> int:
        c = FileConsumer(self, group, topic, list(range(self.P)))
        return sum(1 for _ in c._pending())


class FileConsumer:
    """Static partition assignment (member i of n owns partitions p with p % n == i), byte offsets committed per
    partition with an atomic rename. Records read but not committed are read again after a restart."""

    def __init__(self, log: FileLog, group, topic, parts):
        self.log, self.group, self.topic, self.parts = log, group, topic, parts
        self.odir = log.root / "groups" / group / topic
        self.odir.mkdir(parents=True, exist_ok=True)
        self.pos = {p: self._committed(p) for p in parts}

    def _committed(self, p):
        f = self.odir / f"{p}.offset"
        return int(f.read_text()) if f.exists() else 0

    def _pending(self):
        for p in self.parts:
            seg = self.log._seg(self.topic, p)
            if not seg.exists():
                continue
            with open(seg, "rb") as f:
                f.seek(self.pos[p])
                while True:
                    line = f.readline()
                    if not line.endswith(b"\n"):
                        break
                    yield p, f.tell(), json.loads(line)

    def poll(self, max_records: int = 1, timeout: float = 0.0) -> list:
        end = time.time() + timeout
        while True:
            out = []
            for p, nxt, msg in self._pending():
                if nxt <= self.pos[p]:
                    continue
                out.append(Record(self.topic, p, msg["k"], msg["v"], (p, nxt)))
                self.pos[p] = nxt                      # read position; committed separately
                if len(out) >= max_records:
                    return out
            if out or time.time() >= end:
                return out
            time.sleep(0.05)

    def commit(self, rec: Record) -> None:
        p, nxt = rec.ref
        tmp = self.odir / f"{p}.offset.tmp{os.getpid()}"
        tmp.write_text(str(nxt))
        os.replace(tmp, self.odir / f"{p}.offset")


# --------------------------------------------------------------------------- redis streams
class _Resp:
    """Just enough of the Redis protocol (RESP2) for streams."""

    def __init__(self, host, port):
        self.s = socket.create_connection((host, port), timeout=30)
        self.f = self.s.makefile("rb")

    def __call__(self, *args):
        out = [b"*%d\r\n" % len(args)]
        for a in args:
            a = a if isinstance(a, bytes) else str(a).encode()
            out.append(b"$%d\r\n%s\r\n" % (len(a), a))
        self.s.sendall(b"".join(out))
        return self._read()

    def _read(self):
        line = self.f.readline()
        t, rest = line[:1], line[1:-2]
        if t == b"+":
            return rest.decode()
        if t == b"-":
            raise RuntimeError(rest.decode())
        if t == b":":
            return int(rest)
        if t == b"$":
            n = int(rest)
            if n < 0:
                return None
            data = self.f.read(n + 2)[:-2]
            return data.decode()
        if t == b"*":
            n = int(rest)
            return None if n < 0 else [self._read() for _ in range(n)]
        raise RuntimeError(f"unexpected reply {line!r}")


class RedisStreams:
    def __init__(self, host="127.0.0.1", port=6379, partitions: int = 8, claim_idle_ms: int = 30000):
        self.host, self.port, self.P, self.claim_idle_ms = host, port, partitions, claim_idle_ms
        self.r = _Resp(host, port)

    def _stream(self, topic, p):
        return f"prism:{topic}:{p}"

    def produce(self, topic, key, value):
        self.r("XADD", self._stream(topic, partition_of(key, self.P)), "*", "k", key, "v", json.dumps(value, separators=(",", ":")))

    def consumer(self, group, topic, member=0, members=1):
        return RedisConsumer(self, group, topic, f"{socket.gethostname()}-{os.getpid()}-{member}", self.claim_idle_ms)

    def lag(self, group, topic):
        n = 0
        for p in range(self.P):
            try:
                info = self.r("XINFO", "GROUPS", self._stream(topic, p))
            except RuntimeError:
                continue
            for g in info:
                d = dict(zip(g[::2], g[1::2]))
                if d.get("name") == group:
                    n += int(d.get("lag") or 0) + int(d.get("pending") or 0)
        return n


class RedisConsumer:
    """Every consumer of a group reads every partition; Redis hands each message to one of them. Messages taken
    by a consumer that died are reclaimed after ``claim_idle_ms`` (XAUTOCLAIM)."""

    def __init__(self, bus: RedisStreams, group, topic, name, claim_idle_ms: int = 30000):
        self.bus, self.group, self.topic, self.name, self.idle = bus, group, topic, name, claim_idle_ms
        self.r = _Resp(bus.host, bus.port)
        for p in range(bus.P):
            try:
                self.r("XGROUP", "CREATE", bus._stream(topic, p), group, "0", "MKSTREAM")
            except RuntimeError as e:
                if "BUSYGROUP" not in str(e):
                    raise

    def _rec(self, stream, mid, fields):
        d = dict(zip(fields[::2], fields[1::2]))
        return Record(self.topic, int(stream.rsplit(":", 1)[1]), d["k"], json.loads(d["v"]), (stream, mid))

    def poll(self, max_records=1, timeout=0.0):
        out = []
        for p in range(self.bus.P):                     # first take over work a dead consumer left behind
            s = self.bus._stream(self.topic, p)
            got = self.r("XAUTOCLAIM", s, self.group, self.name, self.idle, "0-0", "COUNT", max_records)
            for mid, fields in (got[1] if got else []) or []:
                if fields:
                    out.append(self._rec(s, mid, fields))
            if len(out) >= max_records:
                return out
        streams = [self.bus._stream(self.topic, p) for p in range(self.bus.P)]
        got = self.r("XREADGROUP", "GROUP", self.group, self.name, "COUNT", max_records - len(out), "BLOCK", int(timeout * 1000) or 1,
                     "STREAMS", *streams, *([">"] * len(streams)))
        for stream, msgs in got or []:              # COUNT applies per stream: keep every message read, or it would sit
            for mid, fields in msgs:                  # pending on this consumer with nobody working on it
                out.append(self._rec(stream, mid, fields))
        return out

    def commit(self, rec):
        stream, mid = rec.ref
        self.r("XACK", stream, self.group, mid)


# --------------------------------------------------------------------------- kafka
class KafkaLog:
    def __init__(self, bootstrap: str, partitions: int = 8):
        from kafka import KafkaProducer                   # optional dependency: pip install kafka-python
        self.bootstrap, self.P = bootstrap, partitions
        self.p = KafkaProducer(bootstrap_servers=bootstrap, key_serializer=str.encode, acks="all",
                               value_serializer=lambda v: json.dumps(v, separators=(",", ":")).encode())

    def produce(self, topic, key, value):
        self.p.send(topic, key=key, value=value, partition=partition_of(key, self.P))
        self.p.flush()

    def consumer(self, group, topic, member=0, members=1):
        from kafka import KafkaConsumer
        c = KafkaConsumer(topic, bootstrap_servers=self.bootstrap, group_id=group, enable_auto_commit=False,
                          auto_offset_reset="earliest", value_deserializer=lambda b: json.loads(b))
        return KafkaConsumerWrap(c, topic)


class KafkaConsumerWrap:
    def __init__(self, c, topic):
        self.c, self.topic = c, topic

    def poll(self, max_records=1, timeout=0.0):
        got = self.c.poll(timeout_ms=int(timeout * 1000), max_records=max_records)
        return [Record(self.topic, tp.partition, m.key.decode(), m.value, (tp, m.offset)) for tp, ms in got.items() for m in ms]

    def commit(self, rec):
        from kafka.structs import OffsetAndMetadata
        tp, off = rec.ref
        self.c.commit({tp: OffsetAndMetadata(off + 1, None)})


def open_bus(url: str, partitions: int = 8):
    if url.startswith("file://"):
        return FileLog(url[7:], partitions)
    if url.startswith("redis://"):
        host, _, port = url[8:].partition(":")
        return RedisStreams(host or "127.0.0.1", int(port or 6379), partitions)
    if url.startswith("kafka://"):
        return KafkaLog(url[8:], partitions)
    raise ValueError(f"unknown bus {url!r}: use file://, redis:// or kafka://")
