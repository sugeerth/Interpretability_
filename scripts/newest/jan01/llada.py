"""LLaDA3.0-Air-Preview (inclusionAI, 125B diffusion language model on the Ling hybrid recipe: KDA linear attention with
an MLA layer every 6th, 512 experts, top-8, sigmoid scores, 8 groups -> 4, balancing bias). The same router readout as
Ling-3.3-flash (Dec 29): per MoE layer the balancing-bias spread, its most extreme expert, and router-row similarity.
The question: does a diffusion model trained with the same router recipe grow the same outlier ('magnet') experts?
Weights only. Writes out_jan01/llada.json."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from hfio import Repo, opn
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "out_jan01", "llada.json")
R = Repo("inclusionAI/LLaDA3.0-Air-Preview"); cfg = json.loads(opn(R.url("config.json"))); t = cfg.get("text_config", cfg)
mla = sorted({int(k.split(".")[2]) for k in R.idx if k.startswith("model.layers.") and "kv_a_proj" in k})
right = sorted({int(k.split(".")[2]) for k in R.idx if k.startswith("model.layers.") and "conv1d_right" in k})
rows = []
for L in range(t["first_k_dense_replace"], t["num_hidden_layers"]):
    W = R.tensor(f"model.layers.{L}.mlp.gate.weight"); b = R.tensor(f"model.layers.{L}.mlp.gate.expert_bias")
    n = np.linalg.norm(W, axis=1); Wn = W / n[:, None]; C = Wn @ Wn.T; np.fill_diagonal(C, -1); mu = W.mean(0)
    e = int(np.argmin(b)); rest = np.delete(b, e); eM = int(np.argmax(b)); restM = np.delete(b, eM)
    cm = lambda v: float(v @ mu / np.linalg.norm(v) / np.linalg.norm(mu))
    rows.append(dict(layer=L, attn="mla" if L in mla else "kda", bias_min=float(b.min()), bias_max=float(b.max()), bias_std=float(b.std()),
        bias_p05=float(np.percentile(b, 5)), bias_p95=float(np.percentile(b, 95)), bias_med=float(np.median(b)),
        min_expert=e, min_z=float((b[e] - rest.mean()) / rest.std()), max_expert=eM, max_z=float((b[eM] - restM.mean()) / restM.std()),
        min_cos_mean_row=cm(W[e]), median_cos_mean_row=float(np.median([cm(W[k]) for k in range(len(W))])), max_cos=float(C.max())))
    r = rows[-1]; print(L, r["attn"], f'bias {r["bias_min"]:.3f}..{r["bias_max"]:.3f} sd {r["bias_std"]:.4f} minz {r["min_z"]:.1f} (e{e}) maxz {r["max_z"]:.1f} maxcos {r["max_cos"]:.3f}', flush=True)
json.dump(dict(model=R.repo, anatomy=dict(layers=t["num_hidden_layers"], hidden=t["hidden_size"], experts=t["num_experts"], top_k=t["num_experts_per_tok"], n_group=t["n_group"],
    topk_group=t["topk_group"], dense_first=t["first_k_dense_replace"], mla_layers=mla, kda_layers=t["num_hidden_layers"] - len(mla), bidirectional_conv_layers=len(right),
    params=124868107953, heads=sorted({k.split(".")[0] for k in R.idx if not k.startswith("model.")})), layers=rows), open(OUT, "w"))
print("wrote", OUT)
