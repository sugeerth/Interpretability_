"""Nemotron-Labs-Cascade-3-30B-A3B against its base, NVIDIA-Nemotron-3-Nano-30B-A3B-Base-BF16: what the post-training changed,
per layer and per part (Mamba, attention, router, shared expert, routed experts), read by HTTP range requests. Nothing is run."""
import sys, json, re, numpy as np
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, '.')
from hdr import get, header, index
A, B = "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-Base-BF16", "nvidia/Nemotron-Labs-Cascade-3-30B-A3B"
IA, IB = index(A), index(B)
def load(repo, idx, name, rows=None):
    u = f"https://huggingface.co/{repo}/resolve/main/{idx[name]}"; h, off = header(u); m = h[name]; a, b = m["data_offsets"]
    shape = m["shape"]
    if rows:  # first `rows` rows only
        per = int(np.prod(shape[1:])) * (2 if m["dtype"] == "BF16" else 4); b = a + rows * per; shape = [rows] + shape[1:]
    buf = get(u, off + a, off + b - 1)
    if m["dtype"] == "BF16":
        x = (np.frombuffer(buf, np.uint16).astype(np.uint32) << 16).view(np.float32)
    else:
        x = np.frombuffer(buf, np.float32)
    return x.reshape(shape).astype(np.float32)
def pair(name, rows=None):
    with ThreadPoolExecutor(2) as ex:
        a, b = ex.map(lambda r: load(*r, name, rows), [(A, IA), (B, IB)])
    return a, b
def rel(a, b): return float(np.linalg.norm(b - a) / (np.linalg.norm(a) + 1e-12))
def prank(d):  # participation ratio of the update's singular values, and share of energy in the top direction
    s = np.linalg.svd(d, compute_uv=False); p = s ** 2
    return float(p.sum() ** 2 / (p ** 2).sum()), float(p[0] / p.sum())
pat = "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME"
SAMPLE = [0, 31, 63, 95, 127]
def layer(i):
    p = f"backbone.layers.{i}."; t = pat[i]; row = dict(layer=i, kind={"M": "mamba", "*": "attention", "E": "moe"}[t], parts={})
    names = [k for k in IA if k.startswith(p) and not re.search(r"experts\.\d+\.", k)]
    if t == "E": names += [p + f"mixer.experts.{e}.{w}.weight" for e in SAMPLE for w in ("up_proj", "down_proj")]
    for n in names:
        a, b = pair(n); key = n[len(p):]
        r = dict(rel=round(rel(a, b), 5))
        if key in ("mixer.out_proj.weight", "mixer.o_proj.weight", "mixer.shared_experts.down_proj.weight"):
            pr, top = prank(b - a); r.update(update_rank=round(pr, 1), top_share=round(top, 4))
        if key.endswith("e_score_correction_bias"):
            r.update(bias_corr=round(float(np.corrcoef(a, b)[0, 1]), 4), bias_shift_mean=round(float((b - a).mean()), 5),
                     bias_shift_std=round(float((b - a).std()), 5), base_bias_std=round(float(a.std()), 5))
        if key == "mixer.gate.weight":
            cos = (a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)
            r.update(row_cos_min=round(float(cos.min()), 4), row_cos_mean=round(float(cos.mean()), 5))
        row["parts"][key] = r
    print(i, row["kind"], {k.replace("mixer.", "")[:22]: v["rel"] for k, v in list(row["parts"].items())[:6]}, flush=True)
    return row
out = dict(base=A, tuned=B, pattern=pat, sampled_experts=SAMPLE, layers=[layer(i) for i in range(52)])
for n in ("backbone.embeddings.weight", "lm_head.weight"):
    a, b = pair(n, rows=16384); out[n] = dict(rel_first_16384_rows=round(rel(a, b), 5),
                                               row_rel_max=round(float((np.linalg.norm(b - a, axis=1) / (np.linalg.norm(a, axis=1) + 1e-9)).max()), 4))
a, b = pair("backbone.norm_f.weight"); out["norm_f"] = round(rel(a, b), 5)
json.dump(out, open("nemo.json", "w"), indent=1); print("done")
