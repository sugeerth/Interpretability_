"""Ling-3.3-flash (inclusionAI, 564B; 72 layers: 63 KDA linear-attention + 9 MLA; 512 experts, top-8, sigmoid scores,
group-limited routing 8 groups -> 4) read from the weights: every MoE layer's router matrix and load-balancing bias.
Routing (modeling file read as text, never run): score = sigmoid(W h); the choice uses score + expert_bias, the mixing
weights use score alone. So expert_bias decides which experts run without changing how much each one counts.
Writes out_dec29/ling.json."""
import json, os, struct, time, urllib.request
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "..", "out_dec29", "ling.json")
R = "inclusionAI/Ling-3.3-flash"; U = lambda f: f"https://huggingface.co/{R}/resolve/main/{f}"
def get(u, a, b):
    for k in range(8):
        try: return urllib.request.urlopen(urllib.request.Request(u, headers={"Range": f"bytes={a}-{b}"}), timeout=300).read()
        except Exception: time.sleep(min(60, 2 ** k))
    raise RuntimeError(u)
H = {}
def header(u):
    if u not in H: n = struct.unpack("<Q", get(u, 0, 7))[0]; H[u] = (json.loads(get(u, 8, 7 + n)), 8 + n)
    return H[u]
def opn(u):
    for k in range(8):
        try: return urllib.request.urlopen(u, timeout=120).read()
        except Exception: time.sleep(15 * (k + 1))
idx = json.loads(opn(U("model.safetensors.index.json")))["weight_map"]
def tensor(name):
    f = idx[name]; h, off = header(U(f)); m = h[name]; a, b = m["data_offsets"]; raw = get(U(f), off + a, off + b - 1)
    if m["dtype"] == "BF16": x = (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32)
    elif m["dtype"] == "F32": x = np.frombuffer(raw, np.float32)
    else: raise ValueError(m["dtype"])
    return x.reshape(m["shape"]).copy()
cfg = json.loads(opn(U("config.json")))["text_config"]
E, G = cfg["num_experts"], cfg["n_group"]
mla = sorted({int(k.split(".")[2]) for k in idx if k.startswith("model.layers.") and "kv_a_proj" in k})
rows = []
for L in range(cfg["first_k_dense_replace"], cfg["num_hidden_layers"]):
    W = tensor(f"model.layers.{L}.mlp.gate.weight"); b = tensor(f"model.layers.{L}.mlp.gate.expert_bias")
    n = np.linalg.norm(W, axis=1); Wn = W / n[:, None]; C = Wn @ Wn.T; np.fill_diagonal(C, -1)
    s = np.linalg.svd(W - W.mean(0), compute_uv=False); er = float((s.sum() ** 2) / (s ** 2).sum())
    gb = b.reshape(G, -1)
    rows.append(dict(layer=L, attn="mla" if L in mla else "kda",
        bias_min=float(b.min()), bias_max=float(b.max()), bias_std=float(b.std()), bias_p05=float(np.percentile(b, 5)), bias_p95=float(np.percentile(b, 95)),
        group_bias_mean=[round(float(x), 4) for x in gb.mean(1)],
        top_bias_experts=[int(i) for i in np.argsort(-b)[:5]], low_bias_experts=[int(i) for i in np.argsort(b)[:5]],
        bias_vs_norm=float(np.corrcoef(b, n)[0, 1]),
        mean_row_norm=float(n.mean()), max_cos=float(C.max()), pairs_cos_gt_05=int((C > 0.5).sum() // 2), mean_abs_cos=float(np.abs(C[C > -1]).mean()),
        eff_rank=round(er, 1), bias=[round(float(x), 5) for x in b]))
    r = rows[-1]; print(L, r["attn"], f'bias {r["bias_min"]:.3f}..{r["bias_max"]:.3f} sd {r["bias_std"]:.3f} | maxcos {r["max_cos"]:.3f} rank {er:.0f} | corr(b,|w|) {r["bias_vs_norm"]:.2f}', flush=True)
json.dump(dict(model=R, anatomy=dict(layers=cfg["num_hidden_layers"], hidden=cfg["hidden_size"], experts=E, top_k=cfg["num_experts_per_tok"], n_group=G, topk_group=cfg["topk_group"],
    shared=cfg["num_shared_experts"], dense_first=cfg["first_k_dense_replace"], mla_layers=mla, kda_layers=cfg["num_hidden_layers"] - len(mla), score="sigmoid", routed_scaling=cfg["routed_scaling_factor"],
    params=564465283888), layers=rows), open(OUT, "w"))
print("wrote", OUT)
