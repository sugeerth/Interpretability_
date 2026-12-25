"""Raw weights of models too big to load here, read over HTTP range requests (web/bundles/raw_big.json).

For each model only the safetensors headers are fetched (a few kilobytes per shard), plus a handful of small tensors:
every layer's two RMSNorm gain vectors and one mid-depth key projection. Nothing is loaded into a model and no code
from the repository runs. All numbers are read from the weights; none is a measurement of behaviour.

    python scripts/bundles/build_raw_big.py
"""
import json
import struct
import sys
import time
import urllib.request
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
MODELS = ["Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-7B-Instruct", "Qwen/Qwen2.5-14B-Instruct", "Qwen/Qwen2.5-32B-Instruct", "Qwen/Qwen2.5-72B-Instruct"]
r = lambda x, k=4: round(float(x), k)


def get(u, a=None, b=None, tries=5):
    for k in range(tries):
        try:
            h = {"Range": f"bytes={a}-{b}"} if a is not None else {}
            return urllib.request.urlopen(urllib.request.Request(u, headers=h), timeout=90).read()
        except Exception:
            time.sleep(2 ** k)
    raise RuntimeError(u)


def main(models):
    out = dict(kind="raw_big", date=time.strftime("%Y-%m-%d"), method="safetensors headers and selected tensors over HTTP range requests; read from weights only", models=[])
    for repo in models:
        t0 = time.time()
        base = f"https://huggingface.co/{repo}/resolve/main/"
        cfg = json.loads(get(base + "config.json"))
        try:
            idx = json.loads(get(base + "model.safetensors.index.json")); shards = sorted(set(idx["weight_map"].values()))
        except RuntimeError:
            shards = ["model.safetensors"]
        heads, where, fetched = {}, {}, 0
        for s in shards:
            n = struct.unpack("<Q", get(base + s, 0, 7))[0]
            h = json.loads(get(base + s, 8, 7 + n)); h.pop("__metadata__", None); fetched += 8 + n
            heads[s] = (h, 8 + n)
            for k in h:
                where[k] = s

        def T(name):
            nonlocal fetched
            s = where[name]; h, off = heads[s]; a, b = h[name]["data_offsets"]
            raw = get(base + s, off + a, off + b - 1); fetched += len(raw)
            return torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).float().reshape(h[name]["shape"])
        groups, nbytes = {}, 0
        for s, (h, _) in heads.items():
            for k, m in h.items():
                c = 1
                for d in m["shape"]:
                    c *= d
                g = "embedding" if "embed" in k else "output head" if "lm_head" in k else "attention" if "self_attn" in k else "MLP" if "mlp" in k else "norms"
                groups[g] = groups.get(g, 0) + c
                nbytes += m["data_offsets"][1] - m["data_offsets"][0]
        L = cfg["num_hidden_layers"]
        ln1, ln2, ln1max, ln2max = [], [], [], []
        for l in range(L):
            a = T(f"model.layers.{l}.input_layernorm.weight"); b = T(f"model.layers.{l}.post_attention_layernorm.weight")
            ln1.append(r(a.abs().mean(), 3)); ln2.append(r(b.abs().mean(), 3)); ln1max.append(r(a.abs().max(), 2)); ln2max.append(r(b.abs().max(), 2))
        fn = T("model.norm.weight")
        k_ = T(f"model.layers.{L // 2}.self_attn.k_proj.weight")
        sv = torch.linalg.svdvals(k_)
        kb = [r(T(f"model.layers.{l}.self_attn.k_proj.bias").abs().max(), 2) for l in (0, L // 2, L - 1)]
        row = dict(model=repo, layers=L, d_model=cfg["hidden_size"], heads=cfg["num_attention_heads"], kv_heads=cfg["num_key_value_heads"], d_mlp=cfg["intermediate_size"],
                   vocab=cfg["vocab_size"], tied=cfg.get("tie_word_embeddings", False), shards=len(shards), tensors=len(where), params=sum(groups.values()), file_bytes=nbytes,
                   groups=groups, bytes_fetched=fetched, seconds=round(time.time() - t0),
                   norm_gain=dict(attn=ln1, mlp=ln2, attn_max=ln1max, mlp_max=ln2max, final_mean=r(fn.abs().mean(), 3), final_max=r(fn.abs().max(), 2)),
                   k_mid=dict(layer=L // 2, shape=list(k_.shape), participation_ratio=r(sv.sum() ** 2 / sv.pow(2).sum(), 1), top_sv_share=r(sv[0] ** 2 / sv.pow(2).sum(), 3)),
                   k_bias_max=dict(zip(["first", "middle", "last"], kb)))
        out["models"].append(row)
        print(repo, row["params"], "params", round(fetched / 1e6, 1), "MB fetched", row["seconds"], "s", flush=True)
        (ROOT / "web/bundles/raw_big.json").write_text(json.dumps(out, separators=(",", ":")))


if __name__ == "__main__":
    main(sys.argv[1:] or MODELS)
