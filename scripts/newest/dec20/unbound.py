"""Qwen4-35B-A3B-Unbound (a full fine-tune that uncensors) against Qwen4-35B-A3B, read over HTTP range requests.
For every layer's residual-writing matrices (attention output, shared expert down_proj, 16 of 256 routed experts' down_proj)
the update ΔW is split by output direction: how much of it lies in the 2-D plane of the Heretic abliteration LoRA
(chance: 2/2048 = 0.1%), how concentrated it is, and what its strongest output directions read as."""
import sys, json, torch
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, '.')
from hdr import get, header, index
A, B = "Qwen/Qwen4-35B-A3B", "nokeepai/Qwen4-35B-A3B-Unbound"
IA, IB = index(A), index(B)
P = "model.language_model.layers."
NE = 16
def raw(repo, idx, n, first=None):
    u = f"https://huggingface.co/{repo}/resolve/main/{idx[n]}"; h, off = header(u); m = h[n]; a, b = m["data_offsets"]; sh = list(m["shape"])
    if first: per = 2 * int(torch.tensor(sh[1:]).prod()); b = a + first * per; sh[0] = first
    return torch.frombuffer(bytearray(get(u, off + a, off + b - 1)), dtype=torch.bfloat16).float().reshape(sh)
def both(n, first=None):
    with ThreadPoolExecutor(2) as ex: fa = ex.submit(raw, A, IA, n, first); fb = ex.submit(raw, B, IB, n, first); return fa.result(), fb.result()
G = torch.load("planes.pt")["trial_010_ref5_th2_kl0.2245"]   # 2048 x 2, orthonormal
rel = lambda a, b: float((b - a).norm() / a.norm())
def anal(D):
    e = float(D.norm() ** 2); pl = float((G.T @ D).norm() ** 2) / e
    U, S, _ = torch.linalg.svd(D, full_matrices=False); s2 = S ** 2
    return dict(plane_share=round(pl, 5), top1_share=round(float(s2[0] / s2.sum()), 4), top1_in_plane=round(float((G.T @ U[:, 0]).norm()), 4)), U[:, :8] * S[:8]
rows, cols = [], []
for l in range(40):
    p = P + f"{l}."; row = dict(layer=l)
    attn = p + ("self_attn.o_proj.weight" if p + "self_attn.o_proj.weight" in IA else "linear_attn.out_proj.weight")
    row["attn_kind"] = "full" if "self_attn" in attn else "linear"
    for key, n, first in (("attn_out", attn, None), ("shared_down", p + "mlp.shared_expert.down_proj.weight", None), ("experts_down", p + "mlp.experts.down_proj", NE)):
        a, b = both(n, first)
        if first:
            D = (b - a).permute(1, 0, 2).reshape(2048, -1); a2 = a.permute(1, 0, 2).reshape(2048, -1)
        else: D, a2 = b - a, a
        r, c = anal(D); r["rel"] = round(float(D.norm() / a2.norm()), 5); row[key] = r; cols.append(c)
    for key, n in (("router", p + "mlp.gate.weight"), ("attn_in", p + ("self_attn.q_proj.weight" if row["attn_kind"] == "full" else "linear_attn.in_proj_qkv.weight"))):
        a, b = both(n); row[key] = round(rel(a, b), 5)
    rows.append(row); print(l, row["attn_kind"], {k: v for k, v in row.items() if k not in ("layer", "attn_kind")}, flush=True)
M = torch.cat(cols, 1); U, S, _ = torch.linalg.svd(M, full_matrices=False); e = S ** 2 / (S ** 2).sum()
torch.save(U[:, :8], "unbound_dirs.pt")
out = dict(base=A, tuned=B, experts_sampled=NE, layers=rows, global_energy_top8=[round(float(x), 4) for x in e[:8]],
           global_dirs_in_plane=[round(float((G.T @ U[:, j]).norm()), 4) for j in range(8)])
json.dump(out, open("unbound.json", "w")); print("global", out["global_energy_top8"], out["global_dirs_in_plane"]); print("done")
