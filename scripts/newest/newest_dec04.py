"""Newest models, 2026-12-04: weight-only reads (HTTP range requests; no repository code runs, nothing is loaded).

* Qwen/Qwen4-35B-A3B: where its 56.8B stored parameters sit (n-gram memory vs experts vs everything else), the
  n-gram memory's own layout, and how each block's output is split across the 4 hyper-connection streams.
* inclusionAI/Qwen3.8-27B-UBTree: a 5-layer draft model fed by five layers of its 27B target (5, 19, 33, 47, 61);
  how much of its input projection each target layer gets, and how its per-depth scales change over the 15 drafted
  positions.

    python scripts/newest/newest_dec04.py          -> web/bundles/newest_dec04.json
"""
import json
import random
import struct
import time
import urllib.request
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
r = lambda x, k=4: round(float(x), k)


def get(u, a=None, b=None, tries=5):
    for k in range(tries):
        try:
            h = {"Range": f"bytes={a}-{b}"} if a is not None else {}
            return urllib.request.urlopen(urllib.request.Request(u, headers=h), timeout=120).read()
        except Exception:
            time.sleep(2 ** k)
    raise RuntimeError(u)


class Repo:
    def __init__(self, repo):
        self.base = f"https://huggingface.co/{repo}/resolve/main/"
        try:
            wm = json.loads(get(self.base + "model.safetensors.index.json"))["weight_map"]
            shards = sorted(set(wm.values()))
        except RuntimeError:
            shards = ["model.safetensors"]
        self.h, self.where, self.fetched = {}, {}, 0
        for s in shards:
            n = struct.unpack("<Q", get(self.base + s, 0, 7))[0]
            h = json.loads(get(self.base + s, 8, 7 + n)); h.pop("__metadata__", None); self.fetched += 8 + n
            for k, v in h.items():
                v["_off"] = 8 + n; self.h[k] = v; self.where[k] = s

    def numel(self, k):
        n = 1
        for d in self.h[k]["shape"]:
            n *= d
        return n

    def raw(self, k, a=0, b=None):
        m = self.h[k]; s, e = m["data_offsets"]; o = m["_off"]
        b = (e - s) if b is None else b
        out = get(self.base + self.where[k], o + s + a, o + s + b - 1); self.fetched += len(out)
        return out

    def T(self, k):
        m = self.h[k]; buf = self.raw(k)
        if m["dtype"] == "BF16":
            return torch.frombuffer(bytearray(buf), dtype=torch.bfloat16).float().reshape(m["shape"])
        if m["dtype"] == "I64":
            return torch.frombuffer(bytearray(buf), dtype=torch.int64).reshape(m["shape"])
        if m["dtype"] == "F32":
            return torch.frombuffer(bytearray(buf), dtype=torch.float32).reshape(m["shape"])
        raise ValueError(m["dtype"])

    def rows(self, k, idx):
        """Selected rows of a 2-D BF16 tensor, one range request each."""
        m = self.h[k]; width = m["shape"][1] * 2
        return torch.stack([torch.frombuffer(bytearray(self.raw(k, i * width, (i + 1) * width)), dtype=torch.bfloat16).float() for i in idx])


def qwen4():
    R = Repo("Qwen/Qwen4-35B-A3B")
    cfg = json.loads(get(R.base + "config.json")); t = cfg["text_config"]
    groups = {}
    for k in R.h:
        g = ("n-gram memory table" if "ngram_embedding.shard" in k else "routed experts" if ".experts." in k else "vision encoder" if k.startswith("model.visual") else
             "multi-token prediction" if k.startswith("mtp.") else "token embeddings and output head" if ("embed_tokens" in k or k == "lm_head.weight") else
             "hyper-connections" if "hyper_connection" in k else "attention (full, linear, indexer)" if ("attn" in k or "self_attn" in k) else
             "n-gram memory (projections)" if ".ple." in k else "shared experts and routers" if ".mlp." in k else "other")
        groups[g] = groups.get(g, 0) + R.numel(k)
    total = sum(groups.values())
    ple = [k for k in R.h if ".ple." in k]
    ple_layer = int(ple[0].split(".layers.")[1].split(".")[0])
    pref = f"model.language_model.layers.{ple_layer}.ple.ple_embedding."
    mult = R.T(pref + "layer_multipliers").tolist()
    vs = R.T(pref + "ngram_heads_vocab_sizes").tolist()
    shard_rows = R.h[pref + "ngram_embedding.shard_0.weight"]["shape"]
    L, hc = t["num_hidden_layers"], t["hc_count"]
    inject = {"attention": [], "mlp": []}
    for l in range(L):
        for nm, key in (("attention", "attn_hyper_connection"), ("mlp", "mlp_hyper_connection")):
            w = R.T(f"model.language_model.layers.{l}.{key}.block_inject_weight.weight")      # [hc, hc * d]
            n = w.norm(dim=1); inject[nm].append([r(x, 4) for x in (n / n.sum()).tolist()])
    lt = t["layer_types"]
    dom = {nm: [max(range(hc), key=lambda j: row[j]) for row in rows] for nm, rows in inject.items()}
    top_share = {nm: r(sum(max(row) for row in rows) / L, 3) for nm, rows in inject.items()}
    return dict(model="Qwen/Qwen4-35B-A3B", created="2026-12-03", stored_params=total, groups={k: groups[k] for k in sorted(groups, key=lambda g: -groups[g])},
                ngram=dict(layer=ple_layer, n=t["ngram_size"], heads_per_ngram=t["heads_per_ngram"], shards=t["split_ngram_parts"], shard_shape=shard_rows,
                           head_vocab_sizes=vs, layer_multipliers=mult, share_of_stored=r(groups["n-gram memory table"] / total, 4)),
                hyper=dict(streams=hc, inject_share=inject, dominant_stream=dom, mean_top_share=top_share, layer_types=lt),
                config=dict(layers=L, d_model=t["hidden_size"], experts=t["num_experts"], top_k=t["num_experts_per_tok"], full_every=t["full_attention_interval"],
                            indexer_budget=t["indexer_budget"], indexer_compress=t["indexer_compress_ratio"], vocab=t["vocab_size"]),
                bytes_fetched=R.fetched)


def ubtree():
    R = Repo("inclusionAI/Qwen3.8-27B-UBTree")
    cfg = json.loads(get(R.base + "config.json")); ids = cfg["target_layer_ids"]; D = cfg["hidden_size"]
    rng = random.Random(0); rows = sorted(rng.sample(range(R.h["fc.weight"]["shape"][0]), 384))
    W = R.rows("fc.weight", rows)                                   # [384, 5 * D]
    blk = torch.stack([W[:, i * D:(i + 1) * D].pow(2).sum() for i in range(len(ids))])
    share = (blk / blk.sum()).tolist()
    # bootstrap over the sampled rows: how stable are the shares?
    g = torch.Generator().manual_seed(1); boots = []
    per_row = torch.stack([W[:, i * D:(i + 1) * D].pow(2).sum(1) for i in range(len(ids))], 1)   # [rows, 5]
    for _ in range(200):
        ix = torch.randint(0, len(rows), (len(rows),), generator=g); s = per_row[ix].sum(0); boots.append((s / s.sum()).tolist())
    B = torch.tensor(boots); lo, hi = B.quantile(0.025, 0).tolist(), B.quantile(0.975, 0).tolist()
    un = R.T("ubtree_selector.depth_conditioner.unary_log_scale").exp().tolist()
    co = R.T("ubtree_selector.depth_conditioner.correction_log_scale").exp().tolist()
    return dict(model="inclusionAI/Qwen3.8-27B-UBTree", created="2026-12-01", target="Qwen/Qwen3.8-27B", target_layers=ids, target_depth=cfg["num_target_layers"],
                fc_shape=R.h["fc.weight"]["shape"], rows_sampled=len(rows), input_share=[r(x) for x in share], ci95=[[r(a), r(b)] for a, b in zip(lo, hi)],
                unary_scale_by_depth=[r(x, 3) for x in un], correction_scale_by_depth=[r(x, 3) for x in co], block_size=cfg["dflash_config"]["block_size"],
                params=sum(R.numel(k) for k in R.h), bytes_fetched=R.fetched)


def main():
    out = dict(kind="newest_dec04", date=time.strftime("%Y-%m-%d"), method="weight-only: safetensors headers and selected tensors over HTTP range requests; nothing measured by intervention",
               skipped=[dict(model="RightNowAI/RightNow-Mini", why="no new weights: its config says the weights are Inkling 2 Mini's, unchanged, and not in the repository"),
                        dict(model="google/medgemma-2-26B-A4B-it", why="gated: the configuration could not be read without accepting the licence"),
                        dict(model="allenai/Molmo3-8B", why="needs the repository's own code; anatomy recorded in the census only"),
                        dict(model="inclusionAI/LemonDecider-4B-preview", why="a bidirectional decision classifier on Qwen3.5-4B (needs its own code); census only"),
                        dict(model="nvidia/asenavln-4b", why="a Qwen3-VL-4B fine-tune for navigation; census only")])
    t0 = time.time(); out["qwen4"] = qwen4(); print("qwen4", out["qwen4"]["ngram"]["share_of_stored"], out["qwen4"]["hyper"]["mean_top_share"], round(time.time() - t0), "s", flush=True)
    t0 = time.time(); out["ubtree"] = ubtree(); print("ubtree", out["ubtree"]["input_share"], round(time.time() - t0), "s", flush=True)
    (ROOT / "web/bundles/newest_dec04.json").write_text(json.dumps(out, separators=(",", ":")))


if __name__ == "__main__":
    main()
