"""INTELLECT-4 (Prime Intellect, RL post-train) against DeepSeek-V4-Flash-Base: router, balancing bias, attention compressor,
hyper-connection mixers and sampled experts, read by HTTP range requests. Nothing is run. Experts are dequantized on both sides
(base: FP8 E4M3 with float32 128x128 block scales; INTELLECT-4: MXFP8, E4M3 with one power-of-two scale per 32 inputs), and the
noise floor is the change re-quantizing the base to MXFP8 alone would cause."""
import sys, json, torch
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, '.')
from hdr import get, header, index
A, B = "deepseek-ai/DeepSeek-V4-Flash-Base", "PrimeIntellect/INTELLECT-4"
IA, IB = index(A), index(B)
DT = {"BF16": torch.bfloat16, "F32": torch.float32, "F8_E4M3": torch.float8_e4m3fn, "U8": torch.uint8}
def raw(repo, idx, n):
    u = f"https://huggingface.co/{repo}/resolve/main/{idx[n]}"; h, off = header(u); m = h[n]; a, b = m["data_offsets"]
    return torch.frombuffer(bytearray(get(u, off + a, off + b - 1)), dtype=DT[m["dtype"]]).reshape(m["shape"])
def deq_base(n):
    w = raw(A, IA, n).float(); s = raw(A, IA, n[:-len("weight")] + "scale").float()
    r, c = w.shape; return w * s.repeat_interleave(r // s.shape[0], 0).repeat_interleave(c // s.shape[1], 1)
def deq_mx(n, w=None, e=None):
    w = raw(B, IB, n).float() if w is None else w; e = raw(B, IB, n + "_scale") if e is None else e
    sc = torch.pow(2.0, e.float() - 127); return w * sc.repeat_interleave(w.shape[1] // e.shape[1], 1)
def to_mx(x):  # re-quantize to MXFP8 (E4M3, power-of-two scale per 32 inputs), the floor for an unchanged weight
    r, c = x.shape; xb = x.reshape(r, c // 32, 32); amax = xb.abs().amax(-1, keepdim=True).clamp_min(1e-30)
    e = torch.ceil(torch.log2(amax / 448.0)); q = (xb / 2 ** e).to(torch.float8_e4m3fn).float()
    return (q * 2 ** e).reshape(r, c)
rel = lambda a, b: float((b - a).norm() / a.norm())
def both(fa, fb):
    with ThreadPoolExecutor(2) as ex: fa, fb = ex.submit(fa), ex.submit(fb); return fa.result(), fb.result()
L = 43; out = dict(base=A, tuned=B, layers=[])
for i in range(L):
    p = f"layers.{i}."; row = dict(layer=i)
    for n in ("ffn.gate.weight", "ffn.gate.bias", "attn.compressor.wgate.weight", "attn.compressor.wkv.weight", "hc_attn_fn", "hc_ffn_fn", "attn.attn_sink"):
        if p + n not in IA or p + n not in IB: continue
        a, b = both(lambda: raw(A, IA, p + n).float(), lambda: raw(B, IB, p + n).float())
        row[n] = round(rel(a, b), 5)
        if n == "ffn.gate.bias":
            d = b - a; row["bias"] = dict(corr=round(float(torch.corrcoef(torch.stack([a, b]))[0, 1]), 4), base_std=round(float(a.std()), 5),
                                          shift_std=round(float(d.std()), 5), shift_mean=round(float(d.mean()), 5),
                                          top_up=[int(x) for x in d.argsort(descending=True)[:5]], top_down=[int(x) for x in d.argsort()[:5]],
                                          a=[round(float(x), 4) for x in a], b=[round(float(x), 4) for x in b])
        if n == "ffn.gate.weight":
            cos = torch.nn.functional.cosine_similarity(a, b, 1); row["gate_row_cos_min"] = round(float(cos.min()), 4); row["gate_row_cos_mean"] = round(float(cos.mean()), 5)
    if i % 6 == 0 or i == L - 1:
        ex = []
        for e in (0, 85, 170, 255):
            for w in ("w1", "w2"):
                n = p + f"ffn.experts.{e}.{w}.weight"
                a, b = both(lambda: deq_base(n), lambda: deq_mx(n))
                ex.append(dict(expert=e, w=w, rel=round(rel(a, b), 5), floor=round(rel(a, to_mx(a)), 5)))
        row["experts"] = ex
        n = p + "attn.wo_a.weight"   # bf16 in INTELLECT-4 (left unquantized), FP8 in the base
        a, b = both(lambda: deq_base(n), lambda: raw(B, IB, n).float()); row["wo_a"] = round(rel(a, b), 5)
    out["layers"].append(row); print(i, {k: v for k, v in row.items() if k not in ("bias", "experts")}, flush=True)
    if "experts" in row: print("   experts", [(x["expert"], x["w"], x["rel"], x["floor"]) for x in row["experts"]], flush=True)
json.dump(out, open("i4.json", "w")); print("done")
