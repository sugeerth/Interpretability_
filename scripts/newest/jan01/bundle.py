"""Assemble web/bundles/newest_jan01.json from ../out_jan01 (all read from the weights; the models are 125B-2.66T).
Usage: python bundle.py OUT"""
import json, os, sys
import numpy as np
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); J = lambda p: json.load(open(os.path.join(D, p)))
r4 = lambda x: round(float(x), 4)
RV, LD, NE, LG = J("out_jan01/river.json"), J("out_jan01/llada.json"), J("out_jan01/neo.json"), J("out_dec29/ling.json")
S = RV["subs"]; V = np.array(RV["visibility"])
river = dict(model=RV["model"], released="2026-12-31", anatomy=RV["anatomy"], final=RV["final"],
             subs=[dict(layer=s["layer"], site=s["site"], read=[r4(x) for x in s["pre"]], write=[r4(x) for x in s["post"]], stay=r4(s["comb_diag"]), dyn=s["dyn_std"]) for s in S],
             visibility=[[r4(x) for x in row] for row in RV["visibility"]],
             summary=dict(readout=[r4(x) for x in RV["final"]["pre"]], stay_median=r4(np.median([s["comb_diag"] for s in S])), stay_min=r4(min(s["comb_diag"] for s in S)),
                          attn_write_top=np.bincount([int(np.argmax(s["post"])) for s in S if s["site"] == "attn"], minlength=4).tolist(),
                          mlp_read_top=np.bincount([int(np.argmax(s["pre"])) for s in S if s["site"] == "mlp"], minlength=4).tolist(),
                          visibility_median=[r4(np.median(V[:, s])) for s in range(4)], readout_dyn_std=r4(RV["final"]["dyn_std"])),
             note="Read from the weights. Each sublayer's stream controller has a fixed part (biases) and a part that depends on the input (scale x projection of the normalised stream state); this reads the fixed part and reports the input-dependent part's typical size (std for unit-variance inputs) beside it. The final readout biases for streams 2 and 3 (-3.2 and -4.9) sit far outside that range (0.36). Visibility: a unit placed on one stream after a sublayer, carried through every later mixing matrix, then weighted by the final readout.")
def zmin(b): b = np.array(b); e = int(np.argmin(b)); rest = np.delete(b, e); return float((b[e] - rest.mean()) / rest.std())
ling_z = [zmin(r["bias"]) for r in LG["layers"]]
llada = dict(model=LD["model"], released="2026-12-30", anatomy=LD["anatomy"],
             layers=[dict(layer=r["layer"], attn=r["attn"], bias_std=r4(r["bias_std"]), bias_min=r4(r["bias_min"]), bias_p05=r4(r["bias_p05"]), bias_med=r4(r["bias_med"]), bias_p95=r4(r["bias_p95"]),
                          bias_max=r4(r["bias_max"]), min_z=round(r["min_z"], 2), min_expert=r["min_expert"], max_cos=r4(r["max_cos"])) for r in LD["layers"]],
             ling=dict(model=LG["model"], min_z=[round(z, 2) for z in ling_z], layers=[r["layer"] for r in LG["layers"]], bias_std=[r4(r["bias_std"]) for r in LG["layers"]], max_cos=[r4(r["max_cos"]) for r in LG["layers"]]),
             summary=dict(worst_z=round(min(r["min_z"] for r in LD["layers"]), 2), worst_layer=min(LD["layers"], key=lambda r: r["min_z"])["layer"], last_z=round(LD["layers"][-1]["min_z"], 2),
                          ling_worst_z=round(min(ling_z), 2), ling_layers_below_z20=sum(z < -20 for z in ling_z), llada_layers_below_z20=sum(r["min_z"] < -20 for r in LD["layers"]),
                          std_first=r4(LD["layers"][0]["bias_std"]), std_last=r4(LD["layers"][-1]["bias_std"]), cos_first=r4(LD["layers"][0]["max_cos"]), cos_last=r4(LD["layers"][-1]["max_cos"])),
             note="Read from the weights, with the same readout as Ling-3.3-flash on Dec 29. min_z: the lowest balancing bias in a layer, in standard deviations of the other 511.")
neo = dict(NE["neo"], released="2027-01-01", note="Read from the weights. beta is the share of each pass's update that is kept (x + beta (h - x)); the gate starts at zero weights and bias, i.e. beta = 0.5. beta on token embeddings is a rough proxy only: the real gate input is the hidden state entering layer 12.")
others = [dict(NE["xing"], released="2026-12-30", what=f"DeepSeek-style MLA with a sparse indexer: {len(NE['xing']['own_indexer_layers']) - 1} of its {NE['xing']['layers']} layers (0, 1, then every 4th from 5) carry their own indexer, the rest reuse one; 256 experts, top-8"),
          dict(NE["lite"], released="2027-01-01", what="Neo-Flash's non-looped sibling: 40 layers, 512 experts top-4, sliding window 128 with global attention every 8th layer")]
skipped = [dict(model="SimeronAI/Marlin-4B, Marlin-9B, TheCodahr/Skeewy-27B and other Qwen3.5 fine-tunes", why="fine-tunes, no architecture change"),
           dict(model="inclusionAI/Uni-Merge-* and Ling-3.3-flash-mxfp4", why="merges and a quantized repack"),
           dict(model="RWKV/RWKV7-G1o-13.3B-20261231", why="a new checkpoint of a known architecture"),
           dict(model="Muse-Glimmer-1.5 repacks (Ora 1.9bpw, PCLQ, FP8 uncensored)", why="quantized or uncensored copies"),
           dict(model="SupraLabs/Supra2.7-Nano", why="0.5M-parameter toy")]
tech = [dict(name="Stream-flow reading of hyper-connections (fixed controllers, linear transport)", by="Prism (extends the Dec 21 NemoChonk flow map to Sinkhorn-mixed streams)", date="2026-12-21",
             url="https://sugeerth.github.io/prism/#newest", applied="River-1: read, write and mixing per sublayer, and each stream's visibility to the output"),
        dict(name="Router balancing-bias census (magnet experts)", by="Prism, Dec 29 (Ling-3.3-flash)", date="2026-12-29", url="https://sugeerth.github.io/prism/#newest",
             applied="LLaDA3.0-Air: the same readout on a diffusion model with the same router recipe")]
out = dict(kind="newest_jan01", date="2027-01-01", river=river, llada=llada, neo=neo, others=others, skipped=skipped, techniques=tech)
json.dump(out, open(sys.argv[1], "w"), indent=1); print(sys.argv[1], os.path.getsize(sys.argv[1]))
