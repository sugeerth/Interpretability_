"""Assemble web/bundles/newest_dec25.json from ../out_dec25 (all read from weights; nothing run). Usage: python bundle.py OUT"""
import json, os, statistics as st, sys
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "out_dec25"); J = lambda n: json.load(open(os.path.join(D, n)))
r4 = lambda x: round(float(x), 4)
Q = J("qkneurons.json")
def agg(kind, m): v = [L[kind][m] for L in Q["layers"]]; return [r4(min(v)), r4(st.median(v)), r4(max(v))]
heads = {k: [h for L in Q["layers"] for h in L[k + "_heads"]] for k in "qk"}
qk = dict(model=Q["model"], base=Q["base"], released="2026-12-22", hidden=Q["hidden"], head_dim=Q["head_dim"], neurons_per_head=256,
          layers=[dict(layer=L["layer"], local=L["local"], looped=L["looped"], q_cover=L["q"]["orig_covered"], k_cover=L["k"]["orig_covered"],
                       q_pair=L["q"]["pair_w"], k_pair=L["k"]["pair_w"], q_in_span=L["q"]["in_span"], k_in_span=L["k"]["in_span"], q_bias=L["q"]["bias"]) for L in Q["layers"]],
          summary={k: dict(heads=len(heads[k]), pair_w=agg(k, "pair_w"), pair_d=agg(k, "pair_d"), in_span=agg(k, "in_span"), cover=agg(k, "orig_covered"),
                           max_head_cover=r4(max(h["orig_covered"] for h in heads[k])), mirror_heads=sum(h["pair_w"] < -0.9 for h in heads[k]), bias=agg(k, "bias")) for k in "qk"},
          chance_in_span=Q["chance_in_span"], chance_cover=r4(256 / Q["hidden"]), layer0_k_partner=Q["layers"][0]["k"]["partner_128"],
          card=dict(kl_512=0.0485, firing_q=0.0499, firing_k=0.0617, alive_q=0.9883, extra_params="251.9M"),
          note="Weight-space comparison only: how much of the original head's input matrix the neurons' input weights span, and whether each neuron's mirror copy from the split-sign initialisation survives. It does not say how the neurons behave on real activations.")
G = J("glm.json"); S1, S2 = G["stage1"], G.get("stage2", [])
def edited(ck, kind): return [r["layer"] for r in S1[ck] if r.get(kind) == "changed"]
kinds = sorted({k for ck in S1 for r in S1[ck] for k in r if k != "layer"})
glm = dict(base="zai-org/GLM-5.4", copies={"derisked": "Blackfrost-Research/GLM-5.4-DERISKED", "obliterated": "OBLITERATUS/GLM-5.4-OBLITERATED"}, released="2026-12-24",
           anatomy=dict(layers=78, prelude=26, loop=28, loop_cycles=2, coda=24, experts=256, top_k=8, shared=1, indexer_layers=22, index_topk=2048, hidden=6144, mtp=1, weights="FP8 E4M3, one E8M0 scale per 32 inputs (MX)", params=753985860610),
           stage1=S1, kinds=kinds, edited={ck: {k: edited(ck, k) for k in kinds} for ck in S1}, stage2=S2, chance_cos=G.get("chance_cos"),
           note="Stage 1: identical shard hash = exact; otherwise two 32 KB byte samples per tensor (small tensors whole). Layers in changed shards whose sampled tensors all match are reported unchanged (the shard was re-serialised or changed elsewhere). Stage 2: dequantized attention output matrices.")
skipped = [dict(model="FermionResearch/Neutrino-2", why="quantized repack of Inkling-2-Mini in a proprietary format (card: base_model_relation quantized)"),
           dict(model="Amazon-FMR/Ergo-bf16", why="studied in the Dec 5 cycle; yvfu/Ergo-bf16 is a re-upload"),
           dict(model="LoyalAI/Loyal-Puli-30B", why="ternary compression of Meta Muse-Glimmer-30B (and a 1.5 version on Muse-Glimmer-1.5): a quantized repack")]
tech = [dict(name="Neuron-based attention (sparse QK neurons)", by="Goodfire", date="2026-12-23", url="https://www.goodfire.com/research/neuron-based-attention-might-just-work", applied="weight analysis of the released QK neurons against the original projections")]
GLx, LA = J("glm_lens.json"), J("glm_lens_all.json")
glm["cuts"] = [dict(layer=r["layer"], **{ck: dict(sv_share=r[ck]["sv_share"], lens=LA[f"{ck}_{r['layer']}"]) for ck in ("derisked", "obliterated") if ck in r}) for r in GLx["layers"]]
glm["census"] = GLx["census"]
glm["lens_note"] = "Logit lens: each direction times the final norm gain, through the output head; both ends listed (a direction's sign is arbitrary). Intermediate-layer lens readings are approximate."
AT = J("atlas.json")
atlas = dict(layer=AT["layer"], vocab=AT["vocab"], fire_quantiles=AT["fire_quantiles"],
             heads=[dict(head=h["head"], kv=h["kv"], top5_share=h["top5_share"], pairs=[dict(score=p["score"], q=dict(id=p["q"]["id"], fire=p["q"]["fire"], top=p["q"]["top"]), k=dict(id=p["k"]["id"], fire=p["k"]["fire"], top=p["k"]["top"])) for p in h["pairs"]]) for h in AT["heads"]],
             note="Direct path from the token embedding at layer 0: the short convolution before attention and the score's clip and position terms are left out. Pair score = decoder dot product x the two neurons' mean activation on their top tokens.")
out = dict(kind="newest_dec25", date="2026-12-25", qk=qk, atlas=atlas, glm=glm, skipped=skipped, techniques=tech)
json.dump(out, open(sys.argv[1], "w"), indent=1); print(sys.argv[1], os.path.getsize(sys.argv[1]))
