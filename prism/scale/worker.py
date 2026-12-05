"""A Prism worker: take shards from the work topic, compute them, write the cells to the store, then acknowledge.

Acknowledging only after the write gives at-least-once processing; the store makes repeats harmless.
Models are loaded once per worker and kept; run state (clean caches) is kept for the last few runs.
"""
from __future__ import annotations

import os
import socket
import time
from collections import OrderedDict

from .work import DONE, WORK, RunState, compute


def load_model(name: str):
    if name == "prism:tiny":                         # the test suite's tiny random GPT-2, for runs without network
        from .testing import tiny_model
        return tiny_model()
    from ..backend import WhiteBoxModel
    return WhiteBoxModel.load(name)


def serve(bus, store, group: str = "prism-workers", member: int = 0, members: int = 1, idle_exit: float = None,
          crash_after: int = None, log=print, preload: list = (), ready=None) -> dict:
    """Run until the topic stays empty for ``idle_exit`` seconds (None: forever). ``crash_after`` makes the worker
    die after computing and storing that many shards but before acknowledging the last one (fault-injection tests)."""
    name = f"{socket.gethostname()}:{os.getpid()}:{member}"
    cons = bus.consumer(group, WORK, member, members)
    models, runs, done = {n: load_model(n) for n in preload}, OrderedDict(), 0
    if ready:
        ready()                                      # e.g. touch a file: this worker has its model and is polling
    idle_since = time.time()
    while True:
        recs = cons.poll(1, timeout=0.5)
        if not recs:
            if idle_exit is not None and time.time() - idle_since > idle_exit:
                return dict(worker=name, units=done)
            continue
        for rec in recs:
            u = rec.value
            spec = u["spec"]
            if spec["model"] not in models:
                models[spec["model"]] = load_model(spec["model"])
            m = models[spec["model"]]
            if u["run"] not in runs:
                runs[u["run"]] = RunState(m, spec)
                while len(runs) > 4:
                    runs.popitem(last=False)
            cells = compute(m, runs[u["run"]], u["kind"], [tuple(c) for c in u["cells"]])
            store.write(u["run"], u["kind"], cells, u["unit"], name)
            done += 1
            if crash_after is not None and done >= crash_after:
                os._exit(17)                         # die without acknowledging: the shard must be redelivered
            cons.commit(rec)
            bus.produce(DONE, u["run"], dict(unit=u["unit"], worker=name, cells=len(cells)))
            log(f"{name} {u['unit']} {len(cells)} cells")
        idle_since = time.time()
