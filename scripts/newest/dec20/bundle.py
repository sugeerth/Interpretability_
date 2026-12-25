"""Assemble web/bundles/newest_dec20.json from the stored outputs of this cycle's scripts (all read from weights; nothing run)."""
import json, glob, os, statistics as st, sys
OUT = sys.argv[1] if len(sys.argv) > 1 else "newest_dec20.json"
r4 = lambda x: round(float(x), 4)
# --- abliteration LoRA: summaries (author's measurements) + our reads of the adapter
lens = json.load(open("lens.json")); ab = json.load(open("lora_read.json"))
trials = []
for t in sorted(lens):
    s = json.load(open(f"lora/{t}.summary.json"))
    trials.append(dict(trial=s["trial"], name=t, refusals=s["refusals"], of=s["total_eval"], refusals_think=s["refusals_think"], of_think=s["total_eval_think"],
                       kl=s["kl_divergence"], modules=s["num_target_modules"], **ab["trials"][t], lens={k: v[:12] for k, v in lens[t].items()}))
trials.sort(key=lambda x: x["refusals"] / x["of"])
abl = dict(model="nchapman/Qwen4-35B-A3B-Heretic-LoRA", base="Qwen/Qwen4-35B-A3B", method=ab["method"], trials=trials, profile=ab["profile"],
           note="Refusal counts and KL are the author's measurements (heretic_summary.json); the subspace, strength and vocabulary reads are ours, from the adapter weights.")
# --- INTELLECT-4
I = json.load(open("i4.json")); L = I["layers"]
biased = [x for x in L if "ffn.gate.bias" in x]
ex = [e for x in L if "experts" in x for e in x["experts"]]
i4 = dict(base=I["base"], tuned=I["tuned"], layers=[{k: v for k, v in x.items() if k != "bias"} for x in L],
          bias_layers=len(biased), bias_unchanged=sum(x["ffn.gate.bias"] == 0 for x in biased), hash_layers=sum("ffn.gate.bias" not in x for x in L),
          gate_rel=[r4(min(x["ffn.gate.weight"] for x in L)), r4(max(x["ffn.gate.weight"] for x in L))],
          gate_row_cos_min=r4(min(x["gate_row_cos_min"] for x in L)),
          experts_rel=[r4(min(e["rel"] for e in ex)), r4(st.median(e["rel"] for e in ex)), r4(max(e["rel"] for e in ex))], experts_sampled=len(ex),
          experts_floor=max(e["floor"] for e in ex),
          floor_note="re-quantizing the base's FP8 experts to INTELLECT-4's MXFP8 format changes them by exactly 0 (the base's block scales are powers of two), so the expert change is the training, not the format")
out = dict(kind="newest_dec20", date="2026-12-20", abliteration=abl, intellect4=i4)
if os.path.exists("nemo.json"): out["cascade3"] = json.load(open("nemo.json"))
if os.path.exists("family.json"): out["family"] = json.load(open("family.json"))
json.dump(out, open(OUT, "w"), separators=(",", ":"), ensure_ascii=False); print(OUT, os.path.getsize(OUT))
# --- summaries for the view
import collections
if "cascade3" in out:
    C = out["cascade3"]; by = collections.defaultdict(list); bias = []
    for L in C["layers"]:
        for k, v in L["parts"].items():
            kk = k.replace("mixer.", "").replace(".weight", "")
            if kk.startswith("experts."): kk = "experts " + kk.split(".")[2] + " (5 of 128)"
            by[(L["kind"], kk)].append(v["rel"])
            if "bias_corr" in v: bias.append(v)
    C["summary"] = sorted([dict(kind=k[0], part=k[1], median=r4(st.median(v)), lo=r4(min(v)), hi=r4(max(v)), n=len(v)) for k, v in by.items()], key=lambda x: -x["median"])
    C["bias_summary"] = dict(layers=len(bias), shift_mean=[r4(min(b["bias_shift_mean"] for b in bias)), r4(max(b["bias_shift_mean"] for b in bias))],
                             corr=[r4(min(b["bias_corr"] for b in bias)), r4(st.median(b["bias_corr"] for b in bias)), r4(max(b["bias_corr"] for b in bias))],
                             shift_std_median=r4(st.median(b["bias_shift_std"] for b in bias)), base_std_median=r4(st.median(b["base_bias_std"] for b in bias)))
    U = [p for L in C["layers"] for p in L["parts"].values() if "update_rank" in p]
    C["update_rank_median"] = round(st.median(p["update_rank"] for p in U), 1); C["update_top_share_max"] = r4(max(p["top_share"] for p in U))
if "family" in out:
    F = out["family"]; T = F["tensors"]
    F["mean_dist"] = {k: r4(st.mean(t["dist"][k] for t in T)) for k in T[0]["dist"]}
    F["mean_cos"] = {k: r4(st.mean(t["cos"][k] for t in T)) for k in T[0]["cos"]}
    F["n_tensors"] = len(T); F.pop("tensors")
json.dump(out, open(OUT, "w"), separators=(",", ":"), ensure_ascii=False); print("with summaries", os.path.getsize(OUT))
