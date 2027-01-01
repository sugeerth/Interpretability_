"""Add the 'uncensor' section to web/bundles/newest_dec20.json: three uncensored releases of three large models, each
compared with its base over HTTP range requests (unbound.py, ds41.py, dsrouter.py, kimi.py; lenses ulens.py, dslens.py).
Everything here is read from weights; no model was run. Usage: python3 uncensor.py <out_dec20 dir> <bundle path>"""
import json, os, statistics as st, sys
D, OUT = sys.argv[1], sys.argv[2]
r4 = lambda x: round(float(x), 4)
J = lambda n: json.load(open(os.path.join(D, n)))
PARTS = ("attn_out", "shared_down", "experts_down")
# --- Qwen4 Unbound: full fine-tune, compared with the Heretic adapter's refusal/harm plane
U = J("unbound.json"); ul = J("ulens.json")
band = [x["layer"] for x in U["layers"] if max(x[p]["plane_share"] for p in PARTS) > 0.01]
unbound = dict(model=U["tuned"], base=U["base"], n_layers=len(U["layers"]), band=[min(band), max(band)],
               layers=[dict(layer=x["layer"], rel=r4(st.mean(x[p]["rel"] for p in PARTS)), plane=r4(max(x[p]["plane_share"] for p in PARTS)),
                            router=x["router"]) for x in U["layers"]],
               router_changed=sum(x["router"] > 0 for x in U["layers"]), chance=r4(2 / 2048),
               global_energy=U["global_energy_top8"][:4], global_in_plane=[r4(v ** 2) for v in U["global_dirs_in_plane"][:4]],
               lens={k: v["tokens"][:12] for k, v in ul.items()})
# --- DeepSeek-V4.1 Obliterated: direction ablation in the native low-precision formats
S = J("ds41.json"); R = J("dsrouter.json"); dl = J("dslens.json")
att = [i for i, t in enumerate(S["top_dirs"]) if t["part"] == "attn_out"]
ds = dict(model=S["tuned"], base=S["base"], n_layers=len(S["layers"]),
          layers=[dict(layer=x["layer"], rel=r4(st.mean(x[p]["rel"] for p in PARTS)), top1=r4(x["attn_out"].get("top1_share", 0)),
                       changed=r4(x["attn_out"].get("changed_share", 0)), router=x.get("router", 0), bias=x.get("router_bias", 0)) for x in S["layers"]],
          cos_layers=[S["top_dirs"][i]["layer"] for i in att], cos=[[S["top_dir_abs_cos"][i][j] for j in att] for i in att],
          router=[dict(layer=x["layer"], top1=x["router_top1"], top2=x["router_top2"], refusal_in_plane=x["refusal_in_router_plane"], rel=x["router_rel"]) for x in R],
          global_energy=S["global_energy_top8"][:4], lens={k: v[:12] for k, v in dl.items()}, experts_sampled=len(S["experts_sampled"]))
# --- Kimi K3.1 Pro OBLITERATED
K = J("kimi.json"); KP = ("attn_out", "shared_down", "routed_up")
def kstat(part, f): return [x[part][f] for x in K["layers"] if part in x and f in x[part]]
ix = {p: [i for i, k in enumerate(K["keys"]) if k.endswith(p)] for p in KP}
cross = {p: dict(adjacent=r4(st.median([K["cross"][i][j] for a, i in enumerate(v) for b, j in enumerate(v) if abs(a - b) == 1])),
                 far=r4(st.median([K["cross"][i][j] for a, i in enumerate(v) for b, j in enumerate(v) if abs(a - b) >= 5])),
                 far_gap_layers=(5 * (K["layers"][1]["layer"] - K["layers"][0]["layer"]) if p != "attn_out" else 60)) for p, v in ix.items()}
summary = {p: dict(rel=[r4(min(kstat(p, "rel"))), r4(max(kstat(p, "rel")))], k50=st.median(kstat(p, "k50")), k90=st.median(kstat(p, "k90")),
                   top8=r4(st.median(kstat(p, "top8"))), rownorm_min=r4(min(r[0] for r in kstat(p, "rownorm"))), n=len(kstat(p, "rel"))) for p in KP}
kimi = dict(summary=summary, cross_summary=cross, chance=r4(8 / 7168), model=K["tuned"], base=K["base"], n_layers=93, layers=K["layers"], keys=K["keys"], cross=K["cross"],
            global_energy=K["global_energy_top8"][:4], dir1_share=K["global_dir1_share"], lens={k: v[:12] for k, v in K["lens"].items()},
            screen=[dict(part=nm, layers=sum(k in r for r in SC), max_change=max(r.get(k, 0) for r in SC)) for SC in [J("kimi_screen.json")]
                    for k, nm in (("gate", "router weights"), ("bias", "balancing bias"), ("q_proj", "attention q_proj"), ("in_norm", "input norm"), ("exp0_w2", "expert 0 down weights (MXFP4 codes)"))])
B = json.load(open(OUT)); B["uncensor"] = dict(unbound=unbound, deepseek=ds, kimi=kimi,
    note="All three compared with their stated base tensor by tensor; relative change ‖W−W₀‖/‖W₀‖ and output directions by SVD. Read from weights; no model was run, so nothing here says how well each one refuses.")
json.dump(B, open(OUT, "w"), separators=(",", ":"), ensure_ascii=False); print(OUT, os.path.getsize(OUT))
