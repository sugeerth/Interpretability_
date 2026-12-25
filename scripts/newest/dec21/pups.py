"""LoyalAI/Pack-of-Pups (8-bit attention/shared expert, ternary routed experts) vs Qwen/Qwen4-35B-A3B. For every layer's
attention output matrix: relative change, and the share of the change inside the Heretic adapter's refusal/harm plane
(chance 2/2048). Format read from the repo's unpack.py as text (code - 127, one scale per 128 inputs); nothing run."""
import sys, json, torch; sys.path.insert(0, '.')
from hdr import get, header, index
P = "LoyalAI/Pack-of-Pups"; Q = "Qwen/Qwen4-35B-A3B"; IQ = index(Q)
G = torch.load("../out_dec20/heretic_plane.pt")  # default Heretic LoRA trial, 2048 x 2
def rd(repo, f, n, dt):
    u = f"https://huggingface.co/{repo}/resolve/main/{f}"; h, off = header(u); m = h[n]; a, b = m["data_offsets"]
    return torch.frombuffer(bytearray(get(u, off + a, off + b - 1)), dtype=dt).reshape(m["shape"])
rows = []
for l in range(40):
    for kind in ("linear_attn.out_proj", "self_attn.o_proj"):
        n = f"model.language_model.layers.{l}.{kind}.weight"
        if n not in IQ: continue
        q = rd(P, "shared.safetensors", n + ".q", torch.uint8).float(); s = rd(P, "shared.safetensors", n + ".s", torch.float16).float().clamp_min(1e-8)
        base = rd(Q, IQ[n], n, torch.bfloat16).float()
        w = ((q.view(s.numel(), -1) - 127) * s.view(-1, 1)).view(base.shape)
        D = w - base; e = float(D.norm() ** 2)
        # floor: re-quantize the base with the same scheme (absmax/127 per 128 inputs) and measure its error
        bb = base.view(-1, 128); sc = bb.abs().amax(1, keepdim=True) / 127; fl = ((torch.round(bb / sc.clamp_min(1e-12)) * sc).view(base.shape) - base)
        r = dict(layer=l, kind=kind.split(".")[0], rel=round(float(D.norm() / base.norm()), 5), floor_rel=round(float(fl.norm() / base.norm()), 5),
                 plane=round(float((G.T @ D).norm() ** 2 / e), 5) if e else 0.0, floor_plane=round(float((G.T @ fl).norm() ** 2 / fl.norm() ** 2), 5))
        print(r, flush=True); rows.append(r)
json.dump(rows, open("pups.json", "w"))
