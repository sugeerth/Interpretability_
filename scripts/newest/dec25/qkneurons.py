"""Goodfire/Inkling-2-Mini-QK-Neurons: what the sparse Q/K neurons are, read from the weights against Inkling-2-Mini.
Reads qk_neurons.safetensors and the base q/k projections over HTTP range requests; nothing is run.
Per layer and head:
  pair_w / pair_d  median cosine between each neuron and its most anti-aligned partner in the head (input weights / decoders);
                   -1 = the split-sign (+/-) pair from initialisation is still a mirror image
  partner_128      share of neurons whose most anti-aligned partner is the neuron 128 places away (the +/- copy)
  in_span          share of each neuron's input weight inside the 128-dim input subspace the original head reads (chance 128/2304)
  lin_cos          cosine (Frobenius) between sum_a d_a w_a^T and the original head matrix (a weak test: sparse neurons are not one linear map)
  orig_covered     share of the original head's input matrix inside the span of its 256 neurons' input weights (chance about 256/2304)
  bias             median neuron bias (negative = a dead zone: neuron off for small inputs)"""
import json, os, struct, sys, time, urllib.request
import numpy as np, torch
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "out_dec25", "qkneurons.json")
G, B = "Goodfire/Inkling-2-Mini-QK-Neurons", "thinkingmachines/Inkling-2-Mini"
def get(u, a, b):
    for k in range(6):
        try: return urllib.request.urlopen(urllib.request.Request(u, headers={"Range": f"bytes={a}-{b}"}), timeout=180).read()
        except Exception: time.sleep(2 ** k)
    raise RuntimeError(u)
H = {}
def header(u):
    if u not in H: n = struct.unpack("<Q", get(u, 0, 7))[0]; H[u] = (json.loads(get(u, 8, 7 + n)), 8 + n)
    return H[u]
def tensor(u, name):
    h, off = header(u); m = h[name]; a, b = m["data_offsets"]; assert m["dtype"] == "BF16"
    raw = np.frombuffer(get(u, off + a, off + b - 1), dtype=np.uint16).astype(np.uint32) << 16
    return torch.from_numpy(raw.view(np.float32).reshape(m["shape"]).copy())
idx = json.loads(urllib.request.urlopen(f"https://huggingface.co/{B}/resolve/main/model.safetensors.index.json", timeout=60).read())["weight_map"]
QU = f"https://huggingface.co/{G}/resolve/main/qk_neurons.safetensors"
bu = lambda k: f"https://huggingface.co/{B}/resolve/main/{idx[k]}"
cfg = json.loads(urllib.request.urlopen(f"https://huggingface.co/{G}/resolve/main/config.json", timeout=60).read()); tc = cfg.get("text_config", cfg)
n_layers, hd, d = tc["num_hidden_layers"], tc["head_dim"], tc["hidden_size"]
def cos(a, b): return (a @ b.T) / (a.norm(dim=1, keepdim=True) * b.norm(dim=1) + 1e-12)
def head_stats(W, bias, D, Wh):
    """W [256,d] neuron input weights, D [256,hd] decoders, Wh [hd,d] original head."""
    n = W.shape[0]; cw = cos(W, W); cd = cos(D, D)
    pw = cw.min(dim=1); pd = cd.min(dim=1)
    partner = (pw.indices - torch.arange(n)).abs() == n // 2
    Qb, _ = torch.linalg.qr(Wh.T)                       # [d,hd] orthonormal basis of the head's input subspace
    span = ((W @ Qb).norm(dim=1) ** 2 / (W.norm(dim=1) ** 2 + 1e-12))
    M = D.T @ W                                          # [hd,d] sum_a d_a w_a^T
    lc = float((M * Wh).sum() / (M.norm() * Wh.norm() + 1e-12))
    U, S, _ = torch.linalg.svd(W.T, full_matrices=False)                    # span of the 256 neuron input weights
    U = U[:, S > S[0] * 1e-3]
    cov = float((Wh @ U).norm() ** 2 / Wh.norm() ** 2)                     # share of the original head's input matrix the neurons can see
    return dict(pair_w=float(pw.values.median()), pair_d=float(pd.values.median()), partner_128=float(partner.float().mean()),
                in_span=float(span.median()), lin_cos=lc, orig_covered=cov, rank=int(U.shape[1]), bias=float(bias.median()))
layers = []
for L in range(n_layers):
    p = f"model.llm.layers.{L}.attn."
    row = dict(layer=L, local=L in tc.get("local_layer_ids", []), looped=tc["loop_config"]["core_start"] <= L < tc["loop_config"]["core_end"])
    for kind, nh, wn, bn, dn, bk in (("q", tc["num_attention_heads"], "wq", "bq", "dec_q", "wq_du"), ("k", tc["num_key_value_heads"], "wk", "bk", "dec_k", "wk_dv")):
        gn = f"model.llm.layers.{L}.attn_norm.weight" if f"model.llm.layers.{L}.attn_norm.weight" in idx else f"model.llm.layers.{L}.{kind}_input_norm.weight"   # global layers norm q and k inputs separately
        g = tensor(bu(gn), gn)
        W = tensor(QU, f"layers.{L}.{wn}"); bias = tensor(QU, f"layers.{L}.{bn}"); D = tensor(QU, f"layers.{L}.{dn}"); Wo = tensor(bu(p + bk + ".weight"), p + bk + ".weight")
        per = []; npr = W.shape[0] // nh
        for h in range(nh):
            Wh = Wo[h * hd:(h + 1) * hd]
            s_raw = head_stats(W[h * npr:(h + 1) * npr], bias[h * npr:(h + 1) * npr], D[h], Wh)
            s_fold = head_stats(W[h * npr:(h + 1) * npr], bias[h * npr:(h + 1) * npr], D[h], Wh * g)   # attention-norm gain folded in
            per.append(s_fold if s_fold["in_span"] >= s_raw["in_span"] else s_raw | {"unfolded": True})
        row[kind] = {k: round(float(np.median([x[k] for x in per])), 4) for k in per[0] if k != "unfolded"} | {"heads_unfolded_better": sum(1 for x in per if x.get("unfolded"))}
        row[kind + "_heads"] = [{k: round(v, 4) for k, v in x.items() if k != "unfolded"} for x in per]
    layers.append(row); print(L, "q", row["q"], "k", row["k"], flush=True)
json.dump(dict(model=G, base=B, hidden=d, head_dim=hd, chance_in_span=round(hd / d, 4), layers=layers), open(OUT, "w"), indent=1)
print("wrote", OUT)
