import os
os.environ["PRISM_DEVICE_MAP"] = ""                      # 4B in fp16 fits one T4; the split map broke check_model
os.environ.setdefault("PRISM_DTYPE", "float16")
# GPU job: DR-Tulu2-4B (Ai2 deep-research agent, Nov 30 2026) against its base, Qwen/Qwen3.5-4B.
import gc, json, time
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from prism.backend import WhiteBoxModel
from prism.compat import check_model
from prism.toolmap import tool_map, tool_chains

TUNED, BASE = "allenai/DR-Tulu2-4B", "Qwen/Qwen3.5-4B"
res = dict(kind="newest_gpu_drtulu", date=time.strftime("%Y-%m-%d"), tuned=TUNED, base=BASE, hardware=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
for name in (BASE, TUNED):
    t0 = time.time()
    m = WhiteBoxModel.load(name)
    chk = check_model(name, model=m)
    row = dict(check_ok=chk["ok"], checks=[{k: c.get(k) for k in ("name", "ok", "error")} for c in chk["checks"]], info=m.info())
    try:
        t = dict(tool_map(m), multi_step=tool_chains(m))
        row["tools"] = dict(right=t["n_correct"], of=t["n_calls"], multi_right=t["multi_step"]["n_correct"], multi_of=t["multi_step"]["n_steps"], exact=t["all_exact"],
                            readable_depth=t["mean_readable_depth"], calls=[dict(user=c["user"][:140], chosen=c["chosen"], expected=c["expected"],
                            depth=c.get("readable_depth"), fix=(c.get("diagnosis") or {}).get("single_fix")) for c in t["calls"]])
    except Exception as e:
        row["tools_error"] = f"{type(e).__name__}: {str(e)[:300]}"
    row["seconds"] = round(time.time() - t0)
    res["base_model" if name == BASE else "tuned_model"] = row
    print(name, row["check_ok"], row.get("tools", {}).get("right"), row.get("tools_error"), row["seconds"], flush=True)
    del m; gc.collect(); torch.cuda.empty_cache()

def files(repo):
    try:
        idx = json.load(open(hf_hub_download(repo, "model.safetensors.index.json")))
        return {k: hf_hub_download(repo, f) for k, f in idx["weight_map"].items()}
    except Exception:
        f = hf_hub_download(repo, "model.safetensors"); 
        with safe_open(f, "pt") as s: return {k: f for k in s.keys()}
fa, fb = files(BASE), files(TUNED)
import re
groups = {}
for k in fb:
    if k not in fa or not k.endswith("weight") or "norm" in k: continue
    m_ = re.search(r"layers\.(\d+)\.(\w+)\.", k)
    if not m_: continue
    l, kind = int(m_.group(1)), m_.group(2)
    with safe_open(fa[k], "pt") as A, safe_open(fb[k], "pt") as B:
        a, b = A.get_tensor(k).float(), B.get_tensor(k).float()
    if a.shape != b.shape: continue
    g = groups.setdefault((l, kind), [0.0, 0.0]); g[0] += float((b - a).pow(2).sum()); g[1] += float(a.pow(2).sum())
res["weight_change"] = [dict(layer=l, part=kind, rel=round((d / max(n, 1e-12)) ** 0.5, 5)) for (l, kind), (d, n) in sorted(groups.items())]
emb = [k for k in fb if "embed_tokens" in k]
if emb:
    with safe_open(fa[emb[0]], "pt") as A, safe_open(fb[emb[0]], "pt") as B:
        a, b = A.get_tensor(emb[0]).float(), B.get_tensor(emb[0]).float()
    res["embedding_change"] = round(float((b - a).norm() / a.norm()), 5)
emit("newest_gpu_drtulu", res)
