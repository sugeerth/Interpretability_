"""Newest models, Dec 13 2026: two new architectures read from the weights only (no repository code run, no model loaded).

ZAYA1.5-8B-Diffusion (Zyphra): 40 layers, each with one mixture-of-experts block of 16 experts, one per token, plus a 17th
  "skip" class (no computation). transformers' ZayaRouter picks top-1 over router probabilities plus a stored balancing bias;
  the skip's bias is -1. Question: can the skip ever be chosen with the biases as stored? Since a probability is in [0, 1], the
  skip's biased score is at most 0, and any real expert with bias > 0 scores above 0, so one such expert per layer rules the
  skip out exactly. Also read: the per-layer residual scales (ZayaResidualScaling) after attention and after the MLP.
Supra2.6-Pro-Base (SupraLabs, 85M): the card says the four added chat tokens (ids 4096-4099) "carry no pretrained signal".
  The input and output embeddings are tied, so the output softmax pushes on every row during pretraining. Question: are
  those four rows still independent random vectors? We read their norms and directions against the 4096 trained rows.
    python scripts/newest/newest_dec13.py   -> web/bundles/newest_dec13.json
"""
import json
import statistics as st
import sys
import tempfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "newest"))
from newest_big_routers import fetch  # noqa: E402  (HTTP range reads of single safetensors tensors)

ZAYA, SUPRA = "Zyphra/ZAYA1.5-8B-Diffusion", "SupraLabs/Supra2.6-Pro-Base"
raw = lambda repo, f: urllib.request.urlopen(f"https://huggingface.co/{repo}/resolve/main/{f}", timeout=120).read()
r4 = lambda v: round(float(v), 4)


def zaya():
    cfg = json.loads(raw(ZAYA, "config.json"))
    idx = json.loads(raw(ZAYA, "model.safetensors.index.json"))["weight_map"]
    L = cfg["num_hidden_layers"]
    names = [f"model.layers.{i}.{k}" for i in range(L) for k in
             ("mlp.gate.balancing_biases", "post_attention_residual_scale.residual_scale", "post_attention_residual_scale.hidden_states_scale",
              "post_mlp_residual_scale.residual_scale", "post_mlp_residual_scale.hidden_states_scale")]
    with ThreadPoolExecutor(8) as ex:
        g = dict(zip(names, ex.map(lambda n: fetch(ZAYA, idx, n).float(), names)))
    layers = []
    for i in range(L):
        p = f"model.layers.{i}."
        b = g[p + "mlp.gate.balancing_biases"]
        layers.append(dict(layer=i, skip_bias=r4(b[-1]), max_expert_bias=r4(b[:-1].max()), min_expert_bias=r4(b[:-1].min()),
                           expert_bias_std=r4(b[:-1].std()), experts_with_positive_bias=int((b[:-1] > 0).sum()),
                           attn_residual_scale=r4(g[p + "post_attention_residual_scale.residual_scale"].abs().mean()),
                           attn_output_scale=r4(g[p + "post_attention_residual_scale.hidden_states_scale"].abs().mean()),
                           mlp_residual_scale=r4(g[p + "post_mlp_residual_scale.residual_scale"].abs().mean()),
                           mlp_output_scale=r4(g[p + "post_mlp_residual_scale.hidden_states_scale"].abs().mean())))
    # skip wins only if p_skip - 1 > p_e + b_e for every expert e; with some b_e > 0 the right side is > 0 >= p_skip - 1
    skip_impossible = [x["layer"] for x in layers if x["max_expert_bias"] > 0 and x["skip_bias"] <= -1]
    rest = [x["mlp_residual_scale"] for x in layers[:-1]]
    return dict(model=ZAYA, config=dict(layers=L, hidden=cfg["hidden_size"], heads=cfg["num_attention_heads"], kv_heads=cfg["num_key_value_heads"],
                                         experts=cfg["num_experts"], top_k=cfg["num_experts_per_tok"], router_classes=cfg["num_experts"] + 1,
                                         router_hidden=cfg["router_hidden_size"], vocab=cfg["vocab_size"], draft_head=cfg["single_forward"]["draft_head_type"],
                                         draft_block=cfg["single_forward"]["block_size"], params=9511905784),
                method=f"{len(names)} small tensors read over HTTP range requests; routing rule from transformers' ZayaRouter (library code, read)",
                measured_by_intervention=False,
                summary=dict(layers_where_skip_is_impossible=len(skip_impossible), layers=L,
                             smallest_max_expert_bias=min(x["max_expert_bias"] for x in layers),
                             last_layer_mlp_residual_scale=layers[-1]["mlp_residual_scale"],
                             other_layers_mlp_residual_scale_range=[min(rest), max(rest)],
                             expert_bias_std_first_last=[layers[0]["expert_bias_std"], layers[-2]["expert_bias_std"], layers[-1]["expert_bias_std"]]),
                layers=layers)


def supra():
    from safetensors import safe_open
    cfg = json.loads(raw(SUPRA, "config.json"))
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "model.safetensors"
        f.write_bytes(raw(SUPRA, "model.safetensors"))
        with safe_open(str(f), "pt") as s:
            E = s.get_tensor("net.embed.weight").float()
            loop_gates, temps = s.get_tensor("net.loop_gates").float().tolist(), s.get_tensor("net.attnres_temp").float().tolist()
    n, base, add = E.norm(dim=1), E[:4096], E[4096:]
    mu = base.mean(0)
    cos = lambda a, b: float(a @ b / (a.norm() * b.norm()))
    pair = [cos(add[i], add[j]) for i in range(4) for j in range(i + 1, 4)]
    g = torch.Generator().manual_seed(0)
    rnd = torch.randn(4, E.shape[1], generator=g)  # control: four independent random rows of the same width
    rpair = [cos(rnd[i], rnd[j]) for i in range(4) for j in range(i + 1, 4)]
    base_cos_mean = torch.nn.functional.cosine_similarity(base, mu[None], dim=1)
    return dict(model=SUPRA, config=dict(layers=cfg["layers"], width=cfg["d"], vocab=cfg["vocab_size"], gdn_ratio=cfg["gdn_ratio"], params=85135291,
                                          loop=[cfg["loop_start"], cfg["loop_end"], cfg["loop_passes"]], attnres=cfg["attnres"]),
                method="model.safetensors (170 MB) read with safetensors; no repository code run",
                measured_by_intervention=False,
                added_tokens=["<|im_start|>", "<|im_end|>", " thinking", "</think>"],
                added_norms=[r4(x) for x in n[4096:]], base_norm_median=r4(n[:4096].median()), base_norm_p01=r4(n[:4096].quantile(0.01)),
                added_norm_ranks=[int((n < n[i]).sum()) + 1 for i in range(4096, 4100)],
                added_pairwise_cos=[r4(x) for x in pair], random_pairwise_cos=[r4(x) for x in rpair],
                added_cos_with_mean_row=[r4(cos(add[i], mu)) for i in range(4)], base_cos_with_mean_row_median=r4(base_cos_mean.median()),
                unused_parts=dict(loop_gates=loop_gates, attnres_temp_distinct=sorted(set(round(t, 4) for t in temps))))


def main():
    out = dict(kind="newest_dec13", date="2026-12-13", since="2026-12-09", zaya=zaya(), supra=supra(),
               techniques_note="No interpretability method from the last two weeks could be verified at a primary source and run on CPU here "
                               "(arxiv.org is not reachable from this session); this cycle reads weights only.")
    (ROOT / "web" / "bundles" / "newest_dec13.json").write_text(json.dumps(out, indent=1))
    z, s = out["zaya"]["summary"], out["supra"]
    print(json.dumps(z))
    print(json.dumps({k: s[k] for k in s if k.startswith("added") or k.startswith("base") or k.startswith("random")}))


if __name__ == "__main__":
    main()
