"""Newest models, Dec 2026: Ai2 Olmicro (hybrid linear/full attention), read from the weights alone.

Olmicro needs its repository's own modeling code, which Prism never runs. Instead this reads individual tensors
straight out of the safetensors files with HTTP range requests (no code from the repository is executed, and no
whole checkpoint is downloaded) and asks two questions:
  1. Memory: each linear-attention head forgets at a rate set by A_log and dt_bias. With the input-dependent part
     at zero, the per-token decay is exp(-exp(A_log) * softplus(dt_bias)); its half-life in tokens is a baseline
     memory span. How does it evolve over the 212 training checkpoints, and across the five sizes?
  2. Change: how much each layer's output matrices move between checkpoints, linear vs full attention vs MLP.
    python scripts/newest/newest_olmicro.py   -> web/bundles/newest_olmicro.json
"""
import json
import math
import struct
import sys
import time
import urllib.request
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
REPO = "allenai/olmicro-275m-base"
SIZES = ["275m", "450m", "810m", "1.4b", "2.7b"]


def url(repo, rev):
    return f"https://huggingface.co/{repo}/resolve/{rev}/model.safetensors"


def get(u, a, b, tries=4):
    for k in range(tries):
        try:
            return urllib.request.urlopen(urllib.request.Request(u, headers={"Range": f"bytes={a}-{b}"}), timeout=60).read()
        except Exception:
            time.sleep(2 ** k)
    raise RuntimeError(u)


def header(u):
    n = struct.unpack("<Q", get(u, 0, 7))[0]
    return json.loads(get(u, 8, 7 + n)), 8 + n


def tensor(u, h, off, name):
    m = h[name]; a, b = m["data_offsets"]
    raw = get(u, off + a, off + b - 1)
    assert m["dtype"] == "BF16"
    t = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).float()
    return t.reshape(m["shape"])


def config(repo):
    return json.loads(urllib.request.urlopen(f"https://huggingface.co/{repo}/raw/main/config.json", timeout=60).read())


def half_life(A_log, dt_bias):
    rate = torch.exp(A_log) * torch.nn.functional.softplus(dt_bias)            # -log(decay) per token
    return [round(math.log(2) / max(float(r), 1e-9), 2) for r in rate]


def memory(repo, rev, cfg):
    u = url(repo, rev); h, off = header(u)
    out = []
    for l, t in enumerate(cfg["layer_types"]):
        if t != "linear_attention":
            continue
        out.append(dict(layer=l, half_life=half_life(tensor(u, h, off, f"model.layers.{l}.linear_attn.A_log"), tensor(u, h, off, f"model.layers.{l}.linear_attn.dt_bias"))))
    return out, (u, h, off)


def main():
    refs = json.loads(urllib.request.urlopen(f"https://huggingface.co/api/models/{REPO}/refs", timeout=60).read())
    revs = sorted(b["name"] for b in refs["branches"] if b["name"] != "main")
    stage = lambda r: int(r[5]); step = lambda r: int(r.split("step")[1])
    revs.sort(key=lambda r: (stage(r), step(r)))
    pick = []                                                     # ~8 per stage, always first and last of each stage
    for s in sorted(set(map(stage, revs))):
        rs = [r for r in revs if stage(r) == s]
        idx = sorted(set([0, len(rs) - 1] + [round(i * (len(rs) - 1) / 7) for i in range(8)]))
        pick += [rs[i] for i in idx]
    cfg = config(REPO)
    lin = [l for l, t in enumerate(cfg["layer_types"]) if t == "linear_attention"]
    print(len(revs), "checkpoints; sampling", len(pick), flush=True)
    traj, prev = [], None
    for r in pick:
        mem, (u, h, off) = memory(REPO, r, cfg)
        mats = {}
        for l, t in enumerate(cfg["layer_types"]):
            mats[f"attn{l}"] = tensor(u, h, off, f"model.layers.{l}.{'linear_attn' if t == 'linear_attention' else 'self_attn'}.o_proj.weight")
            mats[f"mlp{l}"] = tensor(u, h, off, f"model.layers.{l}.mlp.down_proj.weight")
        row = dict(rev=r, stage=stage(r), step=step(r), memory=mem)
        if prev is not None:
            row["change"] = {k: round(float((v - prev[k]).norm() / (prev[k].norm() + 1e-9)), 4) for k, v in mats.items()}
        row["norm"] = {k: round(float(v.norm()), 2) for k, v in mats.items()}
        traj.append(row); prev = mats
        allh = [x for m_ in mem for x in m_["half_life"]]
        print(r, "median half-life", sorted(allh)[len(allh) // 2], "max", max(allh), flush=True)
    sizes = []
    for s in SIZES:
        repo = f"allenai/olmicro-{s}-base"
        c = config(repo); mem, _ = memory(repo, "main", c)
        allh = sorted(x for m_ in mem for x in m_["half_life"])
        sizes.append(dict(size=s, layers=c["num_hidden_layers"], hidden=c["hidden_size"], linear_layers=len(mem), heads_per_layer=c["linear_num_value_heads"],
                          full_layers=c["layer_types"].count("full_attention"), memory=mem, median=allh[len(allh) // 2], p90=allh[int(0.9 * len(allh))], max=allh[-1],
                          share_under_10=round(sum(x < 10 for x in allh) / len(allh), 3), share_over_1000=round(sum(x > 1000 for x in allh) / len(allh), 3)))
        print(s, sizes[-1]["median"], sizes[-1]["p90"], sizes[-1]["max"], flush=True)
    out = dict(kind="newest_olmicro", date=time.strftime("%Y-%m-%d"), repo=REPO, n_checkpoints=len(revs), sampled=len(pick), layer_types=cfg["layer_types"],
               note="Read from the weights alone; the repository's own code was not run. Half-lives use the input-independent part of the decay (a_proj·x = 0), so they are a baseline, not the span on any given text.",
               trajectory=traj, sizes=sizes)
    (ROOT / "web" / "bundles" / "newest_olmicro.json").write_text(json.dumps(out, separators=(",", ":"), allow_nan=False))
    print("done")


if __name__ == "__main__":
    main()
