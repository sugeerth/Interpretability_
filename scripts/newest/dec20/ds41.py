"""DeepSeek-V4.1-Flash-1214-Obliterated (0xSero, refusal-direction ablation done in the native FP8 / MXFP4 formats) against
DeepSeek-V4.1-Flash-1214, read over HTTP range requests. Per layer: attention output wo_b, shared expert w2, 8 of 384 routed
experts' w2 (the matrices that write to the residual stream), plus the router. Each update is split by output direction:
concentration in its top direction, and whether that direction is the same one in every layer."""
import sys, json, re, torch
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, '.')
from hdr import get, header, index
A, B = "deepseek-ai/DeepSeek-V4.1-Flash-1214", "0xSero/DeepSeek-V4.1-Flash-1214-Obliterated"
IA, IB = index(A), index(B)
FP4 = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6])
DT = {"BF16": torch.bfloat16, "F32": torch.float32, "F8_E4M3": torch.float8_e4m3fn, "F8_E8M0": torch.uint8, "U8": torch.uint8, "I8": torch.uint8}
def raw(repo, idx, n):
    u = f"https://huggingface.co/{repo}/resolve/main/{idx[n]}"; h, off = header(u); m = h[n]; a, b = m["data_offsets"]
    return torch.frombuffer(bytearray(get(u, off + a, off + b - 1)), dtype=DT[m["dtype"]]).reshape(m["shape"]), m["dtype"]
def deq(repo, idx, n):
    w, dt = raw(repo, idx, n)
    if dt in ("BF16", "F32"): return w.float()
    s, _ = raw(repo, idx, n[:-len("weight")] + "scale"); s = torch.pow(2.0, s.float() - 127)
    if dt == "I8":  # two E2M1 values per byte, low nibble first; output-direction statistics do not depend on this order
        w = torch.stack([FP4[(w & 15).long()], FP4[(w >> 4).long()]], -1).reshape(w.shape[0], -1)
    else: w = w.float()
    r, c = w.shape; return w * s.repeat_interleave(r // s.shape[0], 0).repeat_interleave(c // s.shape[1], 1)
def both(n):
    with ThreadPoolExecutor(2) as ex: fa = ex.submit(deq, A, IA, n); fb = ex.submit(deq, B, IB, n); return fa.result(), fb.result()
EXP = [0, 48, 96, 144, 192, 240, 288, 336]
rows, tops, cols = [], [], []
for l in range(40):
    p = f"layers.{l}."; row = dict(layer=l)
    items = [("attn_out", [p + "attn.wo_b.weight"]), ("shared_down", [p + "ffn.shared_experts.w2.weight"]), ("experts_down", [p + f"ffn.experts.{e}.w2.weight" for e in EXP])]
    for key, names in items:
        Ds, As = [], []
        for n in names:
            if n not in IA: continue
            a, b = both(n); Ds.append(b - a); As.append(a)
        if not Ds: continue
        D = torch.cat(Ds, 1); a = torch.cat(As, 1); e = float(D.norm() ** 2)
        if e == 0: row[key] = dict(rel=0.0); continue
        U, S, _ = torch.linalg.svd(D, full_matrices=False); s2 = S ** 2
        row[key] = dict(rel=round(float(D.norm() / a.norm()), 6), top1_share=round(float(s2[0] / s2.sum()), 4), top2_share=round(float(s2[:2].sum() / s2.sum()), 4),
                        changed_share=round(float((D != 0).float().mean()), 4))
        tops.append((l, key, U[:, 0], float(S[0]))); cols.append(U[:, :4] * S[:4])
    for key, n in (("router", p + "ffn.gate.weight"), ("router_bias", p + "ffn.gate.bias")):
        if n in IA: a, b = both(n); row[key] = round(float((b - a).norm() / a.norm()), 6)
    rows.append(row); print(l, row, flush=True)
M = torch.cat(cols, 1); U, S, _ = torch.linalg.svd(M, full_matrices=False); e = S ** 2 / (S ** 2).sum()
torch.save(dict(U=U[:, :8], tops=[(l, k, u) for l, k, u, s in tops]), "ds41_dirs.pt")
cos = [[round(abs(float(x[2] @ y[2])), 3) for y in tops] for x in tops]
json.dump(dict(base=A, tuned=B, experts_sampled=EXP, layers=rows, global_energy_top8=[round(float(x), 4) for x in e[:8]],
               top_dirs=[dict(layer=l, part=k, s=round(s, 4)) for l, k, u, s in tops], top_dir_abs_cos=cos), open("ds41.json", "w"))
print("global", [round(float(x), 4) for x in e[:8]]); print("done")
