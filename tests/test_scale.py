"""Prism at scale: the distributed map must equal the single-process map, even when a worker dies mid-shard."""
import multiprocessing as mp
import shutil
import socket
import subprocess
import time

import pytest

from prism import methods as M
from prism.scale import FileLog, ParquetStore, RedisStreams, WORK, assemble, plan, serve
from prism.scale.testing import tiny_model

SPEC = dict(model="prism:tiny", prompt="hello world", corrupt="jello world", target="a", contrast="b")


def _worker(bus_kind, root, member, members, crash_after, port):
    bus = FileLog(root + "/log") if bus_kind == "file" else RedisStreams("127.0.0.1", port, claim_idle_ms=3000)
    serve(bus, ParquetStore(root + "/store"), member=member, members=members, idle_exit=1.5, crash_after=crash_after, log=lambda *a: None)


def _reference():
    m = tiny_model()
    t = M.make_task(m, SPEC["prompt"], SPEC["target"], SPEC["contrast"])
    cor = M.make_task(m, SPEC["corrupt"], SPEC["target"], SPEC["contrast"]).ids
    return m, t, M.activation_patching(m, t, cor)["resid"], M.head_patching(m, t, cor)["heads"]


def _run(bus, root, bus_kind, workers, crash_first=False, port=None):
    m, t, ref_resid, ref_heads = _reference()
    units = plan(SPEC, m.n_layers, t.ids.shape[1], m.n_heads, layers_per_unit=1)
    for u in units:
        bus.produce(WORK, u["unit"], u)
    ctx = mp.get_context("spawn")
    if crash_first:                                  # a worker that dies after storing its first shard, before acknowledging it
        p = ctx.Process(target=_worker, args=(bus_kind, str(root), 0, 1 if bus_kind == "redis" else workers, 1, port)); p.start(); p.join()
        assert p.exitcode == 17
        if bus_kind == "redis":
            time.sleep(3.2)                          # let the message go idle so it can be reclaimed
    ps = [ctx.Process(target=_worker, args=(bus_kind, str(root), i, workers, None, port)) for i in range(workers)]
    [p.start() for p in ps]; [p.join() for p in ps]
    assert all(p.exitcode == 0 for p in ps)
    got = assemble(ParquetStore(str(root / "store")), SPEC, m.n_layers, t.ids.shape[1], m.n_heads)
    assert got["resid_done"] == got["resid_total"] and got["heads_done"] == got["heads_total"]
    for l in range(m.n_layers):
        assert got["resid"][l] == pytest.approx(ref_resid[l], abs=2e-3)
        assert got["heads"][l] == pytest.approx(ref_heads[l], abs=2e-3)
    return got, len(units)


def test_filelog_groups_and_offsets(tmp_path):
    log = FileLog(str(tmp_path), partitions=4)
    for i in range(20):
        log.produce("t", f"k{i}", {"i": i})
    a, b = log.consumer("g", "t", 0, 2), log.consumer("g", "t", 1, 2)
    ra, rb = a.poll(100), b.poll(100)
    assert sorted(r.value["i"] for r in ra + rb) == list(range(20)) and not {r.partition for r in ra} & {r.partition for r in rb}
    for r in ra[:3]:
        a.commit(r)
    again = log.consumer("g", "t", 0, 2).poll(100)          # restart: only what was not committed comes back
    assert len(again) == len(ra) - 3


def test_distributed_map_equals_single_process(tmp_path):
    got, n = _run(FileLog(str(tmp_path / "log")), tmp_path, "file", workers=3)
    assert len(got["resid_workers"]) >= 2


def test_worker_crash_is_redelivered(tmp_path):
    got, n = _run(FileLog(str(tmp_path / "log")), tmp_path, "file", workers=2, crash_first=True)
    assert ParquetStore(str(tmp_path / "store")).files(got["run"]) == n + 1      # the crashed shard was written twice


@pytest.mark.skipif(not shutil.which("redis-server"), reason="redis-server not installed")
def test_redis_streams_with_crash(tmp_path):
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
    srv = subprocess.Popen(["redis-server", "--port", str(port), "--save", "", "--appendonly", "no"], stdout=subprocess.DEVNULL)
    try:
        for _ in range(50):
            try:
                bus = RedisStreams("127.0.0.1", port, claim_idle_ms=3000); break
            except OSError:
                time.sleep(0.1)
        got, n = _run(bus, tmp_path, "redis", workers=2, crash_first=True, port=port)
        assert ParquetStore(str(tmp_path / "store")).files(got["run"]) == n + 1
    finally:
        srv.terminate()
