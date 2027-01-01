"""Newest models, Dec 9 2026: Nex-N3-266B, read from the weights only (no repository code, nothing loaded).

Nex-N3 mixes three attention types across its 43 layers: sliding window (128 tokens), compressed sparse attention
(keys and values pooled 4 to 1, then a learned indexer keeps the top 512), and heavily compressed attention (pooled 128 to 1).
Every head has a learned attention sink: a logit for "attend to nothing", added to the softmax denominator.
Question: does the sink depend on how compressed the layer's memory is? We read every layer's sinks (64 heads each) and,
for context, every routed layer's load-balancing bias over its 256 experts. Read from weights, not measured by intervention.
    python scripts/newest/newest_nex_n3.py   -> web/bundles/newest_nex_n3.json
"""
import json
import statistics as st
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "newest"))
from newest_big_routers import fetch  # noqa: E402  (HTTP range reads of single safetensors tensors)

REPO = "nex-agi/Nex-N3-266B-Base"
raw = lambda f: json.loads(urllib.request.urlopen(f"https://huggingface.co/{REPO}/resolve/main/{f}", timeout=60).read())


def main():
    cfg = raw("config.json")
    idx = raw("model.safetensors.index.json")["weight_map"]
    L, types = cfg["num_hidden_layers"], cfg["layer_types"]
    names = [f"layers.{i}.attn.attn_sink" for i in range(L)] + \
            [f"layers.{i}.ffn.gate.bias" for i in range(L) if f"layers.{i}.ffn.gate.bias" in idx]
    with ThreadPoolExecutor(8) as ex:
        got = dict(zip(names, ex.map(lambda n: fetch(REPO, idx, n), names)))
    layers = []
    for i in range(L):
        s = got[f"layers.{i}.attn.attn_sink"].flatten()
        b = got.get(f"layers.{i}.ffn.gate.bias")
        layers.append(dict(layer=i, type=types[i], compress=cfg["compress_ratios"][i], heads=len(s),
                           sink_mean=round(float(s.mean()), 4), sink_median=round(float(s.median()), 4),
                           sink_min=round(float(s.min()), 4), sink_max=round(float(s.max()), 4),
                           # with no other key, a sink of s holds attention e^s / (e^s + 1) of one equal-logit key
                           bias_std=None if b is None else round(float(b.std()), 4),
                           bias_range=None if b is None else round(float(b.max() - b.min()), 4)))
    by = {}
    for t in sorted(set(types)):
        ls = [x for x in layers if x["type"] == t]
        by[t] = dict(layers=len(ls), sink_median_of_layer_means=round(st.median(x["sink_mean"] for x in ls), 4),
                     sink_layer_means=[x["sink_mean"] for x in ls])
    pairs = [(layers[i]["sink_mean"], layers[i + 1]["sink_mean"]) for i in range(L - 1)
             if layers[i]["compress"] == 4 and layers[i + 1]["compress"] == 128]
    routed = [x for x in layers if x["bias_std"] is not None]
    summary = dict(csa_above_next_hca=sum(a > b for a, b in pairs), pairs=len(pairs),
                   routed_layers=len(routed), routed_layers_with_all_zero_bias=sum(x["bias_range"] == 0 for x in routed))
    out = dict(kind="newest_nex_n3", date="2026-12-09", model=REPO,
               config=dict(layers=L, hidden=cfg["hidden_size"], heads=cfg["num_attention_heads"], kv_heads=cfg["num_key_value_heads"],
                           head_dim=cfg["head_dim"], experts=cfg["n_routed_experts"], shared_experts=cfg["n_shared_experts"],
                           top_k=cfg["num_experts_per_tok"], dense_layers=cfg["first_k_dense_replace"], sliding_window=cfg["sliding_window"],
                           index_topk=cfg["index_topk"], hyper_connections=cfg["hc_mult"], max_positions=cfg["max_position_embeddings"],
                           compress_rates=cfg["compress_rates"]),
               method="attention-sink and router-bias tensors read by HTTP range requests; no code run, no model loaded",
               measured_by_intervention=False, summary=summary, by_type=by, layers=layers)
    (ROOT / "web" / "bundles" / "newest_nex_n3.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(summary), json.dumps({t: v['sink_median_of_layer_means'] for t, v in by.items()}))
    for x in layers:
        print(x["layer"], x["type"][:12], x["compress"], x["sink_mean"], x["sink_min"], x["sink_max"], x["bias_std"])


if __name__ == "__main__":
    main()
