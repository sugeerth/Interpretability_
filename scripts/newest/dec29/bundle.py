"""Assemble web/bundles/newest_dec29.json from ../out_dec29. Ling-3.3-flash: read from the weights. Pascal Mini Base:
measured by running a reimplementation (interventions on its routing). Usage: python bundle.py OUT"""
import json, os, sys
import numpy as np
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "out_dec29"); J = lambda n: json.load(open(os.path.join(D, n)))
r4 = lambda x: round(float(x), 4)
L, P, Q = J("ling.json"), J("ling_pairs.json"), J("pascal.json")
layers = []
for r in L["layers"]:
    b = np.array(r["bias"])
    layers.append(dict(layer=r["layer"], attn=r["attn"], bias_min=r4(r["bias_min"]), bias_p05=r4(r["bias_p05"]), bias_med=r4(np.median(b)), bias_p95=r4(r["bias_p95"]),
                       bias_max=r4(r["bias_max"]), bias_std=r4(r["bias_std"]), min_expert=int(np.argmin(b)), max_cos=r4(r["max_cos"]), pairs_cos_gt_05=r["pairs_cos_gt_05"],
                       eff_rank=r["eff_rank"], mean_abs_cos=r4(r["mean_abs_cos"])))
ling = dict(model=L["model"], released="2026-12-24", anatomy=L["anatomy"], layers=layers, pairs=P["pairs"], magnet=P["magnet"],
            note="Read from the weights. Routing (modeling file read as text): score = sigmoid(router row . h); experts are chosen by score + expert_bias inside the best 4 of 8 groups, then mixed by score alone, so the bias changes which experts run, not how much each counts. Under this kind of balancing the bias falls while an expert is over-used. Output overlap: mean squared cosine of the principal angles between two experts' top-32 output directions (down-projection), which ignores hidden-unit order; chance 32/4096.")
U = np.array(Q["usage"])  # [pass, block, expert]
share = (U / U.sum(-1, keepdims=True)).round(4).tolist()
pascal = dict(model=Q["model"], released="2026-12-27", anatomy=dict(params=1098312198, hidden=1536, prelude=2, core=4, passes=2, coda=2, experts=34, top_k=2, shared=1, vocab=49152,
              shared_across_passes="attention, norms, experts", per_pass="router, alpha, pass embedding", languages="Brazilian Portuguese and English, 15B tokens"),
              docs=Q["docs"], tokens_per_doc=Q["tokens_per_doc"], alpha=Q["alpha"][:2], nats=Q["nats"], bpb=Q["bpb"], report_bpb=Q["report_bpb"],
              overlap=Q["overlap"], overlap_chance=Q["overlap_chance"], usage_share=share,
              note="Measured: the model was reimplemented from the technical report's equations (2)-(5) in plain PyTorch (the repository ships no code; none was run) and run on 40 Portuguese and 40 English Wikipedia articles (first 512 tokens each, Nov 2023 dump). Validated by bits per byte against the report's own two-pass and one-pass figures. Overlap: mean number of shared experts between the two passes' top-2 choices at the same core layer and token (chance 2x2/34).")
skipped = [dict(model="plasmova/Superintelligence-1", why="73M-parameter hobby model with custom code (20 layers, hidden 512)"),
           dict(model="Emergent-Knowledge/kestrel-1.6 and VTXAI/vtx-n1", why="~98M custom models (linear attention plus n-gram lookup tables); custom code only"),
           dict(model="Blackfrost-AI/CYBER-FROST-3.8 and InfronAI/Qwen4-35B-A3B-Cyber", why="fine-tunes of existing Qwen4 models, no architecture change"),
           dict(model="llm-jp/sci-llm-jp-4-8b-thinking", why="Llama-architecture 8B fine-tune, no architecture change"),
           dict(model="many GGUF, MLX, abliterated and uncensored copies", why="quantized repacks or uncensored copies")]
tech = [dict(name="Routing ablation on a looped MoE: make the second pass reuse the first pass's router", by="Aspas Labs, Pascal technical report", date="2026-12-27",
             url="https://huggingface.co/aspaslabs/pascal-mini-base/blob/main/technical-report.pdf", applied="re-measured on the released 1.1B checkpoint (the report measured it on 118M ablation models)"),
        dict(name="Expert specialization vs routing (Specialization Before Routing)", by="Kariyama and Koyama", date="2026-12", url="https://arxiv.org/abs/2612.03136",
             applied="motivates asking whether experts the router treats alike are alike: router-row similarity vs output-subspace overlap in Ling-3.3-flash")]
out = dict(kind="newest_dec29", date="2026-12-29", ling=ling, pascal=pascal, skipped=skipped, techniques=tech)
json.dump(out, open(sys.argv[1], "w"), indent=1); print(sys.argv[1], os.path.getsize(sys.argv[1]))
