"""Kimi-K3.1-Pro-OBLITERATED (OBLITERATUS) against MoonshotAI/Kimi-K3.1-Pro: the three residual-writing
matrices (attention o_proj, shared-expert down_proj, routed_expert_up_proj which carries every routed
expert's output), read over HTTP range requests. Per matrix: relative change, effective rank of the update
(directions for 50% / 90% of its energy), row-norm ratio, top-8 output directions. Then cross-layer
overlap of those subspaces, a global SVD, and a vocabulary read through lm_head."""
import sys, json, base64, torch; sys.path.insert(0, '.')
from kscreen import rows, B, O, ib, io
P = "language_model.model.layers.%d."
M = {"attn_out": "self_attn.o_proj.weight", "shared_down": "block_sparse_moe.shared_experts.down_proj.weight",
     "routed_up": "block_sparse_moe.routed_expert_up_proj.weight"}
LAY = list(range(0, 93, 4)); OLAY = set(range(0, 93, 12))
def dirs(d, k=8):
    e, V = torch.linalg.eigh(d @ d.T); e = e.flip(0).clamp(min=0); V = V.flip(1); f = e / e.sum(); c = f.cumsum(0)
    return V[:, :k] * e[:k].sqrt(), dict(top1=round(float(f[0]), 4), top8=round(float(c[7]), 4), k50=int((c < .5).sum()) + 1, k90=int((c < .9).sum()) + 1)
rowsout, D = [], {}
for L in LAY:
    r = {"layer": L}
    for p, s in M.items():
        if p == "attn_out" and L not in OLAY: continue
        k = P % L + s
        if k not in ib: continue
        a, b = rows(B, ib, k, 10**6), rows(O, io, k, 10**6); d = b - a
        r[p] = dict(rel=round(float(d.norm() / a.norm()), 5))
        if d.norm() > 0:
            U, st = dirs(d); r[p].update(st); D[(L, p)] = U
            rn = b.norm(dim=1) / a.norm(dim=1).clamp(min=1e-8); r[p]["rownorm"] = [round(float(rn.min()), 4), round(float(rn.max()), 4)]
        del a, b, d
    print(L, r, flush=True); rowsout.append(r)
keys = sorted(D); Q = {kk: torch.linalg.qr(D[kk])[0] for kk in keys}
def ov(x, y): return float((Q[x].T @ D[y]).norm() ** 2 / D[y].norm() ** 2)  # share of y's top-8 energy inside x's top-8 span
cross = [[round(ov(x, y), 3) for y in keys] for x in keys]
S = torch.cat([D[kk] / D[kk].norm() for kk in keys], 1); Ug, Sg, _ = torch.linalg.svd(S, full_matrices=False)
eg = (Sg ** 2 / (Sg ** 2).sum())[:8]
per = {f"{kk[0]}:{kk[1]}": round(float((Ug[:, :1].T @ D[kk]).norm() ** 2 / D[kk].norm() ** 2), 4) for kk in keys}
torch.save(Ug[:, :8], "kimi_dirs.pt")
# lens
ranks = {}
for line in open("tiktoken.model", "rb"):
    t, i = line.split(); ranks[int(i)] = base64.b64decode(t)
dec = lambda i: ranks.get(i, b"?").decode("utf-8", "replace")
g = rows(B, ib, "language_model.model.norm.weight")
H = "language_model.lm_head.weight"; lens = {}
W = rows(B, ib, H, 10**7); W.mul_(g)
for j in range(4):
    for sg in (1, -1):
        s = W @ (sg * Ug[:, j]); s = (s - s.mean()) / s.std(); top = s.topk(25).indices.tolist()
        lens[f"dir{j+1}{'+' if sg > 0 else '-'}"] = [dec(i) for i in top]; print(j + 1, sg, lens[f"dir{j+1}{'+' if sg > 0 else '-'}"][:15], flush=True)
json.dump(dict(base=B, tuned=O, layers=rowsout, keys=[f"{a}:{b}" for a, b in keys], cross=cross,
               global_energy_top8=[round(float(x), 4) for x in eg], global_dir1_share=per, lens=lens), open("kimi.json", "w"), ensure_ascii=False)
print("done")
