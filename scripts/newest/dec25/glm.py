"""Two uncensorings of GLM-5.4 (Blackfrost DERISKED, OBLITERATUS OBLITERATED) against zai-org/GLM-5.4, from the weights only.
Stage 1, where each edit is: shard SHA-256 from the Hub tree (exact: identical shard = identical tensors), then for tensors
in changed shards two 32 KB byte samples (or the whole tensor if small) compared with the base (sampled).
Stage 2, what each edit removed: for chosen layers, dequantize the FP8 attention output matrix (MX: one E8M0 scale per 32 inputs) of base
and copy, take the change dW, its relative size and its top output direction (left singular vector, 6144-dim, the direction
written into the residual stream), and compare the two copies' directions layer by layer. Nothing is run."""
import json, os, re, struct, sys, time, urllib.error, urllib.request
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "..", "out_dec25", "glm.json")
BASE, COPIES = "zai-org/GLM-5.4", {"derisked": "Blackfrost-Research/GLM-5.4-DERISKED", "obliterated": "OBLITERATUS/GLM-5.4-OBLITERATED"}
def get(u, a, b):
    for k in range(6):
        try: return urllib.request.urlopen(urllib.request.Request(u, headers={"Range": f"bytes={a}-{b}"}), timeout=300).read()
        except Exception: time.sleep(2 ** k)
    raise RuntimeError(u)
H = {}
def header(u):
    if u not in H: n = struct.unpack("<Q", get(u, 0, 7))[0]; H[u] = (json.loads(get(u, 8, 7 + n)), 8 + n)
    return H[u]
def opn(u):
    for k in range(8):
        try: return urllib.request.urlopen(u, timeout=120)
        except urllib.error.HTTPError as e:
            if e.code != 429: raise
            time.sleep(15 * (k + 1))
    raise RuntimeError(u)
def tree(repo):
    u = f"https://huggingface.co/api/models/{repo}/tree/main?recursive=true&expand=true"; out = []
    while u:
        r = opn(u); out += json.loads(r.read())
        m = re.search(r'<([^>]+)>;\s*rel="next"', r.headers.get("Link", "") or ""); u = m.group(1) if m else None
    return {x["path"]: (x.get("lfs") or {}).get("oid") for x in out if x["path"].endswith(".safetensors")}
idx = json.loads(opn(f"https://huggingface.co/{BASE}/resolve/main/model.safetensors.index.json").read())["weight_map"]
url = lambda repo, f: f"https://huggingface.co/{repo}/resolve/main/{f}"
TF = os.path.join(HERE, "..", "out_dec25", "glm_shards.json")          # shard SHA-256 per repo, cached
T = json.load(open(TF)) if os.path.exists(TF) else {k: tree(r) for k, r in [("base", BASE)] + list(COPIES.items())}
json.dump(T, open(TF, "w"), indent=0)
def raw(repo, name, slices=None):
    f = idx[name]; h, off = header(url(repo, f)); m = h[name]; a, b = m["data_offsets"]
    if slices is None: return get(url(repo, f), off + a, off + b - 1), m
    n = b - a; return b"".join(get(url(repo, f), off + a + int(n * s), off + a + min(n, int(n * s) + 32768) - 1) for s in slices), m
BC = {}
def status(ck, name):
    f = idx[name]
    if T[ck][f] == T["base"][f]: return "same"                               # exact
    h, _ = header(url(BASE, f)); n = h[name]["data_offsets"][1] - h[name]["data_offsets"][0]
    sl = None if n <= 262144 else (0.31, 0.77)
    if name not in BC: BC[name] = raw(BASE, name, sl)[0]                     # base sample read once for both copies
    return "same*" if BC[name] == raw(COPIES[ck], name, sl)[0] else "changed"   # * sampled
P = "model.language_model.layers."
KINDS = ["self_attn.q_a_proj.weight", "self_attn.q_b_proj.weight", "self_attn.kv_a_proj_with_mqa.weight", "self_attn.kv_b_proj.weight", "self_attn.o_proj.weight",
         "mlp.gate.weight", "mlp.shared_experts.down_proj.weight", "mlp.shared_experts.up_proj.weight", "mlp.down_proj.weight",
         "mlp.experts.0.down_proj.weight", "mlp.experts.255.down_proj.weight", "mlp.experts.0.up_proj.weight", "input_layernorm.weight", "post_attention_layernorm.weight"]
n_layers = 1 + max(int(m.group(1)) for k in idx for m in [re.match(r"model\.language_model\.layers\.(\d+)\.", k)] if m)
# Layers 45 on sample fewer kinds (rate limits): the residual writers, one input projection, the router and one norm.
FAST = ["self_attn.q_b_proj.weight", "self_attn.o_proj.weight", "mlp.gate.weight", "mlp.shared_experts.down_proj.weight", "mlp.down_proj.weight",
        "mlp.experts.0.down_proj.weight", "mlp.experts.255.down_proj.weight", "input_layernorm.weight"]
CK = os.path.join(HERE, "..", "out_dec25", "glm_stage1_ckpt.json")        # per-layer checkpoint (resume)
stage1 = json.load(open(CK)) if os.path.exists(CK) else {ck: [] for ck in COPIES}
for L in range(len(stage1["derisked"]), n_layers):
    kinds = KINDS if L < 45 else FAST
    for ck in COPIES:
        row = {"layer": L}
        for kd in kinds:
            if P + f"{L}." + kd in idx: row[kd.replace(".weight", "")] = status(ck, P + f"{L}." + kd)
        stage1[ck].append(row)
    print(L, {ck: "".join("x" if v == "changed" else "." for k, v in stage1[ck][-1].items() if k != "layer") for ck in COPIES}, flush=True)
    json.dump(stage1, open(CK, "w"))
json.dump(dict(stage1=stage1), open(OUT, "w"))
def deq(repo, name):
    b, m = raw(repo, name); w = torch.frombuffer(bytearray(b), dtype=torch.float8_e4m3fn).reshape(m["shape"]).float()
    sb, sm = raw(repo, name + "_scale_inv")
    if sm["dtype"] == "U8": s = torch.exp2(torch.frombuffer(bytearray(sb), dtype=torch.uint8).reshape(sm["shape"]).float() - 127)   # MX: E8M0 exponent per block
    else: s = torch.frombuffer(bytearray(sb), dtype=torch.float32 if sm["dtype"] == "F32" else torch.bfloat16).reshape(sm["shape"]).float()
    r0, r1 = -(-w.shape[0] // s.shape[0]), -(-w.shape[1] // s.shape[1])     # block size per dim (1x32 here)
    return w * s.repeat_interleave(r0, 0)[: w.shape[0]].repeat_interleave(r1, 1)[:, : w.shape[1]]
both = [r["layer"] for r, s in zip(stage1["derisked"], stage1["obliterated"]) if r.get("self_attn.o_proj") == "changed" and s.get("self_attn.o_proj") == "changed"]
pick = sorted(set(both[:: max(1, len(both) // 6)][:6] + both[-1:]))
stage2 = []
for L in pick:
    name = P + f"{L}.self_attn.o_proj.weight"; W0 = deq(BASE, name); row = {"layer": L}; dirs = {}
    for ck, repo in COPIES.items():
        dW = deq(repo, name) - W0; U, S, _ = torch.linalg.svd(dW, full_matrices=False)
        dirs[ck] = U[:, 0]; dirs[ck + "3"] = U[:, :3].clone(); row[ck] = dict(rel=round(float(dW.norm() / W0.norm()), 5), top1_share=round(float(S[0] ** 2 / (S ** 2).sum()), 4), top3_share=round(float((S[:3] ** 2).sum() / (S ** 2).sum()), 4))
        del dW, U
    row["cos_between"] = round(abs(float(dirs["derisked"] @ dirs["obliterated"])), 4)
    row["d_in_o3"] = round(float((dirs["obliterated3"].T @ dirs["derisked"]).norm() ** 2), 4)       # share of DERISKED's top direction inside OBLITERATED's top-3 subspace (chance 3/6144)
    row["o_in_d3"] = round(float((dirs["derisked3"].T @ dirs["obliterated"]).norm() ** 2), 4)
    stage2.append(row); print("stage2", row, flush=True)
    json.dump(dict(stage1=stage1, stage2=stage2, n_layers=n_layers, hidden=6144, chance_cos=round(1 / 6144 ** 0.5, 4)), open(OUT, "w"))
print("wrote", OUT)
