"""Store the adapter reads: per trial the energy in the top 4 global output directions, overlap of its 2-D plane with the default's,
layers touched; for the default, the per-layer edit size by module."""
import json, glob, torch, urllib.request
from lora import load
import lora2
R = "https://huggingface.co/nchapman/Qwen4-35B-A3B-Heretic-LoRA/resolve/main/pareto/"
res = {}
G = lora2.res["trial_010_ref5_th2_kl0.2245"]["G"]
for t, r in lora2.res.items():
    open(f"lora/{t}.summary.json", "wb").write(urllib.request.urlopen(R + t + "/heretic_summary.json").read())
    layers = sorted({l for (l, *_) in r["per"]})
    res[t] = dict(energy_top4=r["energy_top"], plane_overlap_with_default=round(float((r["G"].T @ G).pow(2).sum() / 2), 4), layers=[layers[0], layers[-1]])
prof = {}
for (l, k, e, U, S) in lora2.res["trial_010_ref5_th2_kl0.2245"]["per"]:
    prof.setdefault(l, {}).setdefault("expert" if k == "expert" else ("attention" if k in ("o_proj", "out_proj") else "shared"), []).append(float(S.norm()))
profile = [dict(layer=l, **{k: round(sum(v) / len(v), 4) for k, v in d.items()}) for l, d in sorted(prof.items())]
json.dump(dict(method="each module's update B·A read from adapter_model.safetensors; output directions from its SVD; the global plane is the top 2 directions of all modules' scaled output directions stacked; the vocabulary read projects each plane direction on Qwen4's lm_head (no final-norm gain: the model merges 4 hyper-connection streams first)",
               trials=res, profile=profile), open("lora_read.json", "w"))
print(json.dumps(res, indent=0)[:800])
