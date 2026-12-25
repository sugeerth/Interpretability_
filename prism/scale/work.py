"""Splitting a map's expensive measurements into shards, computing a shard, and putting the map back together.

A run is (model, clean prompt, corrupted prompt, target, contrast). Its exact measurements are independent cells:
  resid  (layer, position): restore the clean residual stream there in the corrupted run   = activation_patching
  heads  (layer, head):     restore one head's clean output in the corrupted run          = head_patching
Each cell's value is (metric(patched) - metric(corrupted)) / (metric(clean) - metric(corrupted)), computed with the
same code path as the single-process methods, so a distributed run can be checked against one.
"""
from __future__ import annotations

import hashlib
import json

import torch

from ..backend import Hook, WhiteBoxModel
from ..methods import make_task

WORK, DONE = "prism.work", "prism.done"


def run_id(spec: dict) -> str:
    return hashlib.sha1(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:12]


def plan(spec: dict, n_layers: int, n_tokens: int, n_heads: int, layers_per_unit: int = 2, kinds=("resid", "heads")) -> list:
    rid, units = run_id(spec), []
    for kind in kinds:
        width = n_tokens if kind == "resid" else n_heads
        for l0 in range(0, n_layers, layers_per_unit):
            cells = [(l, i) for l in range(l0, min(n_layers, l0 + layers_per_unit)) for i in range(width)]
            units.append(dict(run=rid, spec=spec, kind=kind, cells=cells, unit=f"{rid}/{kind}/{l0}"))
    return units


class RunState:
    """What every shard of a run needs: tasks, clean caches, the two reference metrics (computed once per worker)."""

    def __init__(self, m: WhiteBoxModel, spec: dict):
        self.task = make_task(m, spec["prompt"], target=spec.get("target"), contrast=spec.get("contrast"))
        self.cor = make_task(m, spec["corrupt"], target=spec.get("target"), contrast=spec.get("contrast")).ids
        if self.cor.shape != self.task.ids.shape:
            raise ValueError("clean and corrupted prompts must tokenize to the same length")
        with torch.no_grad():
            self.clean = m.forward(self.task.ids, cache=["resid_pre", "z"])
            self.m_clean = float(self.task.metric(self.clean.logits))
            self.m_cor = float(self.task.metric(m.forward(self.cor).logits))
        self.denom = (self.m_clean - self.m_cor) or 1e-9


def compute(m: WhiteBoxModel, st: RunState, kind: str, cells: list, batch: int = 64) -> list:
    out, dh = [], m.d_z // m.n_heads
    for start in range(0, len(cells), batch):
        chunk = cells[start:start + batch]

        def mk(layer):
            rows = [(j, i) for j, (l, i) in enumerate(chunk) if l == layer]

            def fn(t):
                t = t.clone()
                for j, i in rows:
                    if kind == "resid":
                        t[j, i] = st.clean.resid_pre[layer][0, i]
                    else:
                        t[j, :, i * dh:(i + 1) * dh] = st.clean.z[layer][0, :, i * dh:(i + 1) * dh]
                return t
            return fn
        site = "resid_pre" if kind == "resid" else "z"
        with torch.no_grad():
            vals = st.task.metric(m.forward(st.cor.expand(len(chunk), -1), hooks=[Hook(site, l, mk(l)) for l in {l for l, _ in chunk}]).logits)
        out += [(l, i, (float(v) - st.m_cor) / st.denom) for (l, i), v in zip(chunk, vals)]
    return out


def assemble(store, spec: dict, n_layers: int, n_tokens: int, n_heads: int) -> dict:
    """The map's patching fields from the store, with how complete they are and how many workers wrote them."""
    rid, res = run_id(spec), {}
    for kind, width in (("resid", n_tokens), ("heads", n_heads)):
        got = store.read(rid, kind)
        res[kind] = [[(round(got[(l, i)][0], 3) if (l, i) in got else None) for i in range(width)] for l in range(n_layers)]
        res[f"{kind}_done"] = len(got)
        res[f"{kind}_total"] = n_layers * width
        res[f"{kind}_workers"] = sorted({w for _, w in got.values()})
    res["run"] = rid
    return res
