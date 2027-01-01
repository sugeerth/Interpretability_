"""Arcee Neo-Flash-Base (426B looped MoE): layers 12-35 run 3 times. After each pass, following the modeling file (read as
text, never run): x <- x + beta (h - x), beta = sigmoid(w_r . rmsnorm(x) + b_r), one gate per token, role r = first,
middle or last pass. The gate is initialised at zero (beta = 0.5). Reads the trained gate: beta at its bias, the spread
its weight allows for a unit-variance input (|w_r|), and, as a rough proxy input only, beta on every token embedding
(the real gate input is the hidden state entering layer 12). Also records Xing4.1-Flash and Neo-Lite anatomy.
Writes out_jan01/neo.json."""
import json, os, re, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from hfio import Repo, opn
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "out_jan01", "neo.json")
sig = lambda z: 1 / (1 + np.exp(-z))
R = Repo("arcee-ai/Neo-Flash-Base"); c = json.loads(opn(R.url("config.json")))
w = R.tensor("model.loop_gate.weight").reshape(3, -1); b = R.tensor("model.loop_gate.bias").reshape(3)
E = R.tensor("model.embed_tokens.weight"); X = E / np.sqrt((E ** 2).mean(1, keepdims=True) + 1e-6)
roles = []
for r, name in enumerate(["first pass", "middle pass", "last pass"]):
    z = X @ w[r] + b[r]; nw = float(np.linalg.norm(w[r]))
    roles.append(dict(role=name, bias=float(b[r]), beta_at_bias=float(sig(b[r])), w_norm=nw, beta_minus_1sd=float(sig(b[r] - nw)), beta_plus_1sd=float(sig(b[r] + nw)),
                      beta_on_embeddings_p05_p50_p95=[float(x) for x in np.percentile(sig(z), [5, 50, 95])]))
    print(roles[-1], flush=True)
Cn = w / np.linalg.norm(w, axis=1, keepdims=True)
neo = dict(model=R.repo, anatomy=dict(layers=c["num_hidden_layers"], hidden=c["hidden_size"], loop_start=c["loop_start"], loop_end=c["loop_end"], loop_passes=c["loop_passes"],
    experts=c["num_experts"], top_k=c["num_experts_per_tok"], shared=c["num_shared_experts"], dense_layers=c["num_dense_layers"], global_every=c["global_attn_every_n_layers"],
    sliding_window=c["sliding_window"], params=426064281027, effective_layers=c["num_hidden_layers"] + (c["loop_passes"] - 1) * (c["loop_end"] - c["loop_start"])),
    roles=roles, role_cos=(Cn @ Cn.T).round(4).tolist())
X2 = Repo("XingChen-AGI/Xing4.1-Flash"); xc = json.loads(opn(X2.url("config.json")))
own = sorted({int(k.split(".")[2]) for k in X2.idx if ".indexer.wk." in k})
xing = dict(model=X2.repo, layers=xc["num_hidden_layers"], hidden=xc["hidden_size"], experts=xc["n_routed_experts"], top_k=xc["num_experts_per_tok"], shared=xc["n_shared_experts"],
            dense_first=xc["first_k_dense_replace"], attention="MLA", index_topk=xc["index_topk"], own_indexer_layers=own, mtp=xc["num_nextn_predict_layers"], params=286106822656)
print("xing own indexers", own)
lc = json.loads(opn("https://huggingface.co/arcee-ai/Neo-Lite-Base/resolve/main/config.json"))
lite = dict(model="arcee-ai/Neo-Lite-Base", layers=lc["num_hidden_layers"], hidden=lc["hidden_size"], experts=lc["num_experts"], top_k=lc["num_experts_per_tok"],
            dense_layers=lc["num_dense_layers"], global_every=lc["global_attn_every_n_layers"], sliding_window=lc["sliding_window"], looped=False, params=206323722112)
json.dump(dict(neo=neo, xing=xing, lite=lite), open(OUT, "w"), indent=1); print("wrote", OUT)
