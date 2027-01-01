"""River-1-Base (riverai-org, 2.66T): its 4-stream residual (DS-mHC) read from the weights. Per sublayer (attention and
MoE in each of 62 layers), following the modeling file (read as text, never run):
  read = sum_s pre_s x_s,  pre = softmax(m_pre*scale0 + pre_bias)
  x <- comb^T x + post (x) branch,  post = 2 sigmoid(softcap3(m_post*scale1 + post_bias)),  comb = Sinkhorn(softmax(m_comb*scale2 + residual_bias))
where m = (x / rms(x)) @ projection^T depends on the input. This reads the fixed part (biases; m = 0) and estimates how
large the input-dependent part is: std of m*scale for an input with unit-variance entries = |scale| x row norm.
Then a linear flow: where a write from one sublayer lands when later sublayers read, with the fixed controllers.
Writes out_jan01/river.json."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from hfio import Repo
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "out_jan01", "river.json")
R = Repo("riverai-org/River-1-Base"); cfg = json.loads(__import__("hfio").opn(R.url("config.json")))
n, nl = cfg["mhc_streams"], cfg["num_hidden_layers"]
sm = lambda z: np.exp(z - z.max(-1, keepdims=True)) / np.exp(z - z.max(-1, keepdims=True)).sum(-1, keepdims=True)
cap = lambda z, c: z / np.sqrt(1 + (z / c) ** 2)
def sinkhorn(z, it=cfg["mhc_sinkhorn_iters"], eps=cfg["mhc_eps"]):
    c = sm(z) + eps; c = c / (c.sum(0, keepdims=True) + eps)
    for _ in range(it - 1): c = c / (c.sum(1, keepdims=True) + eps); c = c / (c.sum(0, keepdims=True) + eps)
    return c
subs = []
for L in range(nl):
    for site in ("attn", "mlp"):
        p = f"layers.{L}.{site}.mhc."; P = R.tensor(p + "projection"); sc = R.tensor(p + "scale")
        pb, qb, rb = R.tensor(p + "pre_bias"), R.tensor(p + "post_bias"), R.tensor(p + "residual_bias")
        rn = np.linalg.norm(P, axis=1)
        pre, post, comb = sm(pb), 2 / (1 + np.exp(-cap(qb, cfg["mhc_post_softcap"]))), sinkhorn(rb)
        dyn = [float(abs(sc[0]) * rn[:n].mean()), float(abs(sc[1]) * rn[n:2 * n].mean()), float(abs(sc[2]) * rn[2 * n:].mean())]
        subs.append(dict(layer=L, site=site, pre=pre.round(4).tolist(), post=post.round(4).tolist(), comb=comb.round(4).tolist(),
                         pre_bias=pb.round(4).tolist(), post_bias=qb.round(4).tolist(), res_bias=rb.round(4).tolist(), scale=sc.round(5).tolist(),
                         dyn_std=[round(x, 4) for x in dyn], bias_spread=[float(pb.std()), float(qb.std()), float(rb.std())], comb_diag=float(np.trace(comb) / n)))
        s = subs[-1]; print(L, site, "pre", s["pre"], "post", s["post"], "diag", round(s["comb_diag"], 3), "dyn", s["dyn_std"], flush=True)
fb, fP, fs = R.tensor("final.mhc.bias"), R.tensor("final.mhc.projection"), R.tensor("final.mhc.scale")
final = dict(pre=sm(fb).round(4).tolist(), bias=fb.round(4).tolist(), dyn_std=float(abs(fs[0]) * np.linalg.norm(fP, axis=1).mean()))
# linear flow with the fixed controllers: a write at sublayer k lands as post_k on the streams; each later sublayer j
# transports x <- comb_j^T x; sublayer j reads pre_j . x. reach[k][j] = read weight of j on k's write.
S = len(subs); reach = np.zeros((S, S + 1))
for k in range(S):
    v = np.array(subs[k]["post"])
    for j in range(k + 1, S):
        reach[k, j] = float(np.array(subs[j]["pre"]) @ v); v = np.array(subs[j]["comb"]).T @ v
    reach[k, S] = float(np.array(final["pre"]) @ v)
json.dump(dict(model=R.repo, anatomy=dict(layers=nl, hidden=cfg["hidden_size"], streams=n, experts=cfg["num_experts"], top_k=cfg["num_experts_per_token"],
    shared=cfg["num_shared_experts"], latent_dim=cfg["latent_dim"], global_every=cfg["global_every"], sliding_window=cfg["sliding_window"],
    engram=cfg["engram_config"], params=2661500656025, sinkhorn_iters=cfg["mhc_sinkhorn_iters"]), subs=subs, final=final, reach=reach.round(4).tolist()), open(OUT, "w"))
print("final pre", final, "wrote", OUT)
# visibility: a unit placed on one stream right after sublayer k, transported through every later mixing matrix,
# then weighted by the final readout. 1 = fully read out; ~0 = never reaches the output (with the fixed controllers).
J = json.load(open(OUT)); fin = np.array(J["final"]["pre"]); vis = []
for k in range(S):
    row = []
    for s in range(n):
        v = np.eye(n)[s]
        for j in range(k + 1, S): v = np.array(subs[j]["comb"]).T @ v
        row.append(round(float(fin @ v), 4))
    vis.append(row)
J["visibility"] = vis; json.dump(J, open(OUT, "w")); print("visibility after layer 10/30/50 (attn):", vis[20], vis[60], vis[100])
