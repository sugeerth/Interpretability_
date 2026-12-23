"""Assemble web/bundles/newest_dec21.json from ../out_dec21 (all read from weights; nothing run). Usage: python bundle.py OUT"""
import json, os, statistics as st, sys
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "out_dec21"); J = lambda n: json.load(open(os.path.join(D, n)))
r4 = lambda x: round(float(x), 4)
W = J("wide_roles.json"); Pn, Pf = J("nemochonk_nano_params.json"), J("nemochonk_flash_params.json")
def anat(p, name, repo):
    pat = p["hybrid_layer_pattern"]
    return dict(name=name, repo=repo, dim=p["dim"], blocks=len(pat), pattern=pat, gated_delta=pat.count("M"), sparse_attention=pat.count("*"),
                moe=pat.count("E"), dense=pat.count("-"), experts=p["moe"]["num_experts"], top_k=p["moe"]["num_experts_per_tok"],
                expert_latent=p["moe"]["expert_latent_dim"], indexer_topk=p["dsa"]["topk"],
                streams=p["residual"]["wide_residual"]["num_residuals"], retention_init=p["residual"]["wide_residual"]["retention"]["init"],
                max_forget=p["residual"]["wide_residual"]["retention"]["max_forget"], householder=p["gdp"]["num_householder"], vocab=p["vocab_size"])
nemo = dict(models=[anat(Pn, "NemoChonk-Nano-95B-A7B", "mistralai/NemoChonk-Nano-95B-A7B-Preview"), anat(Pf, "NemoChonk-Flash-422B-A24B", "mistralai/NemoChonk-Flash-422B-A24B-Preview")],
            roles={k: {a: b for a, b in v.items()} for k, v in W.items()},
            note="Read/write/retention logits are stored values. Softmax over streams for reading and forget = max_forget*sigmoid(logit) (which gives the stated init 0.999 at logit -4.6) are our assumptions; Mistral's code was not run. Stream numbering is arbitrary: the three are symmetric at init.")
P = J("pups.json"); E = [r for r in P if r["rel"] > 1.5 * r["floor_rel"]]; U = [r for r in P if r not in E]
pups = dict(model="LoyalAI/Pack-of-Pups", base="Qwen/Qwen4-35B-A3B", layers=P, edited=[r["layer"] for r in E], n_edited=len(E), n_layers=len(P),
            edited_rel=[r4(min(r["rel"] for r in E)), r4(max(r["rel"] for r in E))], edited_plane=[r4(min(r["plane"] for r in E)), r4(max(r["plane"] for r in E))],
            unchanged_ratio=[r4(min(r["rel"] / r["floor_rel"] for r in U)), r4(max(r["rel"] / r["floor_rel"] for r in U))],
            floor_plane=[r4(min(r["floor_plane"] for r in P)), r4(max(r["floor_plane"] for r in P))], unbound_plane_max=0.37, chance=r4(2 / 2048))
import re
R = J("wrobel.json")
for r in R:
    m = re.search(r"layers\.(\d+)\.", r["name"]); r["layer"] = int(m.group(1)) if m else -1
stated = [(-1, -1, 0.6, "embeddings"), (0, 7, 0.5, "layers 0–7"), (8, 15, 0.3, "layers 8–15"), (16, 23, 0.1, "layers 16–23")]
wro = dict(model="SlayerLab/Wrobel-1.7B-Base", parents=["LiquidAI/LFM3-1.7B-Base", "SlayerLab/Wrobel-1.7B-Preview"], tensors=R,
           schedule=[dict(span=s, stated=a, n=len(xs), lo=min(xs), hi=max(xs)) for lo, hi, a, s in stated for xs in [[r["a"] for r in R if lo <= r["layer"] <= hi]]],
           resid=[r4(min(r["resid_rel"] for r in R)), r4(st.median(r["resid_rel"] for r in R)), r4(max(r["resid_rel"] for r in R))],
           prev_rel_median=r4(st.median(r["prev_rel"] for r in R)))
F = J("flow.json")
def flowsum(k):
    o = F[k]; Bk = o["blocks"]; w = W[k]["work_stream"]; outs = max(range(3), key=lambda s: o["readout"][s]); n = len(o["pattern"])
    wr = [b for b in Bk if b["write"]]; tot = sum(b["direct"] for b in wr)
    rel = sorted(((b["read"][w] * b["write"][outs] * b["survive"][outs], i) for i, b in enumerate(Bk) if b["read"] and b["write"]), reverse=True)
    rt = sum(r for r, _ in rel); c = 0; half = 0
    for r, _ in rel:
        c += r; half += 1
        if c >= rt / 2: break
    return dict(work=w, out=outs, third=3 - w - outs, first_half_direct_share=r4(sum(b["direct"] for b in wr if b["layer"] < n / 2) / tot),
                relay_half_blocks=half, top_relays=[dict(i=i, layer=Bk[i]["layer"], type=Bk[i]["type"], relay=r4(r), read_work=r4(Bk[i]["read"][w]), write_out=r4(Bk[i]["write"][outs])) for r, i in rel[:6]],
                first_write_survival=Bk[0]["survive"])
flow = {k: dict(F[k], summary=flowsum(k)) for k in ("nano", "flash")}
census = [dict(family="NemoChonk Nano / Flash (Mistral)", streams="3", evidence="connection tensors are only 3-number logit vectors per block, with no projection matrix: the wiring is fixed and readable from the weights", src="safetensors index"),
          dict(family="Qwen4 35B-A3B", streams="4", evidence="hyper-connections; which stream a block draws from varies by layer (Dec 4 study)", src="newest_dec04"),
          dict(family="DeepSeek-V4 / V4.1, INTELLECT-4", streams="4", evidence="hc_mult 4, hc_sinkhorn_iters 20", src="config.json"),
          dict(family="Kimi K3.1 Pro", streams="1", evidence="attn_res_block_size 12", src="config.json"),
          dict(family="Nemotron-Labs-Cascade-3 30B-A3B", streams="1", evidence="no multi-stream keys", src="config.json")]
out = dict(kind="newest_dec21", date="2026-12-21", nemochonk=nemo, flow=flow, census=census, pups=pups, wrobel=wro,
           techniques=[dict(name="Parameter decomposition (VPD)", url="https://arxiv.org/html/2610.20748", used=False, why="newest method found by search; needs training on the model, not feasible on CPU this cycle")])
json.dump(out, open(sys.argv[1], "w"), separators=(",", ":"), ensure_ascii=False); print(sys.argv[1], os.path.getsize(sys.argv[1]))
