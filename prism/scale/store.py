"""Measurement store: an append-only Parquet dataset partitioned by run and kind (``run=<id>/kind=<k>/``).

Workers only ever add files, so any number can write at once without coordination, on a local disk or any
filesystem pyarrow can reach (an object store included). Delivery is at-least-once, so the same cell can be written
twice; readers keep the newest row per (run, kind, layer, index). That makes every write idempotent.
"""
from __future__ import annotations

import os
import time
import uuid
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

SCHEMA = pa.schema([("run", pa.string()), ("kind", pa.string()), ("layer", pa.int32()), ("index", pa.int32()),
                    ("value", pa.float64()), ("unit", pa.string()), ("worker", pa.string()), ("ts", pa.float64())])


class ParquetStore:
    def __init__(self, root: str):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def write(self, run: str, kind: str, cells: list, unit: str, worker: str) -> Path:
        """cells: [(layer, index, value)]. One immutable file per call."""
        now = time.time()
        t = pa.table({"run": [run] * len(cells), "kind": [kind] * len(cells), "layer": [c[0] for c in cells],
                      "index": [c[1] for c in cells], "value": [float(c[2]) for c in cells], "unit": [unit] * len(cells),
                      "worker": [worker] * len(cells), "ts": [now] * len(cells)}, schema=SCHEMA)
        d = self.root / f"run={run}" / f"kind={kind}"
        d.mkdir(parents=True, exist_ok=True)
        tmp = d / f".{uuid.uuid4().hex}.tmp"
        pq.write_table(t, tmp)
        out = d / f"{int(now * 1e6)}-{uuid.uuid4().hex[:8]}.parquet"
        os.replace(tmp, out)                              # readers never see half a file
        return out

    def read(self, run: str, kind: str) -> dict:
        """{(layer, index): (value, worker)}, newest write wins."""
        d = self.root / f"run={run}" / f"kind={kind}"
        best = {}
        for f in sorted(d.glob("*.parquet")) if d.exists() else []:
            t = pq.read_table(f).to_pydict()
            for l, i, v, w, ts in zip(t["layer"], t["index"], t["value"], t["worker"], t["ts"]):
                if (l, i) not in best or ts >= best[(l, i)][2]:
                    best[(l, i)] = (v, w, ts)
        return {k: (v, w) for k, (v, w, _) in best.items()}

    def files(self, run: str) -> int:
        return sum(1 for _ in (self.root / f"run={run}").rglob("*.parquet"))
