"""SlayerLab/Wrobel-1.7B-Base vs its stated merge parents (LiquidAI/LFM3-1.7B-Base, SlayerLab/Wrobel-1.7B-Preview).
A linear merge W = B + a (P - B) gives coefficient a = <W-B, P-B>/|P-B|^2 per tensor; the residual left over is what the
long-context training added. Tensors read over HTTP range requests."""
import sys, json, torch; sys.path.insert(0, '.')
from hdr import get, header, index
R = {"base": "LiquidAI/LFM3-1.7B-Base", "prev": "SlayerLab/Wrobel-1.7B-Preview", "new": "SlayerLab/Wrobel-1.7B-Base"}
def files(r):
    ix = index(r)
    if ix: return ix
    u = f"https://huggingface.co/{r}/resolve/main/model.safetensors"; h, _ = header(u); return {k: "model.safetensors" for k in h if k != "__metadata__"}
IX = {k: files(r) for k, r in R.items()}
def rd(k, n):
    u = f"https://huggingface.co/{R[k]}/resolve/main/{IX[k][n]}"; h, off = header(u); m = h[n]; a, b = m["data_offsets"]
    return torch.frombuffer(bytearray(get(u, off + a, off + b - 1)), dtype=torch.bfloat16).float().reshape(m["shape"])
names = [n for n in IX["new"] if n in IX["base"] and n in IX["prev"] and (n.endswith("embed_tokens.weight") or any(s in n for s in (".out_proj.weight", ".o_proj.weight", ".w2.weight", "down_proj.weight", "feed_forward.w2")))]
rows = []
for n in sorted(names):
    B, P, W = rd("base", n), rd("prev", n), rd("new", n); d = P - B; e = float((d * d).sum())
    if e == 0: continue
    a = float(((W - B) * d).sum()) / e; res = W - B - a * d
    r = dict(name=n, a=round(a, 4), resid_rel=round(float(res.norm() / B.norm()), 5), prev_rel=round(float(d.norm() / B.norm()), 5))
    print(r, flush=True); rows.append(r)
json.dump(rows, open("wrobel.json", "w"))
