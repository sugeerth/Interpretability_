"""Newest models, Dec 5 2026: Black Forest Labs flung-8b, a language *flow* model, read from the weights alone.

flung-8b does not predict the next token. It writes 128-token blocks by denoising continuous token vectors from
Gaussian noise (t = 1) to clean (t = 0.01) over 64 steps, with a FLUX-style transformer: 34 blocks, each with
two adaLN modulations that turn the denoising time into a per-channel shift, scale and gate. It needs its
repository's own code, which Prism never runs. This reads individual tensors with HTTP range requests and
reimplements only the three small functions it needs (read as text from modeling_flung.py at the pinned revision):

    c(t)        = time_embed(sinusoid(t))  [+ ref_time_embed(sinusoid(t_ref)) when a flow-map jump is taken]
    gate_k(b,t) = rows 2D..3D of blocks.b.mod_k.lin.weight  @  silu(c(t))         (k = 1 attention, 2 MLP)
    x <- x + gate_k * sublayer_k(...)

so |gate| is the exact factor on everything a block writes to the residual stream at time t. Question: which
blocks does the denoising clock switch on and off? Read from weights; nothing is run end to end.

    python scripts/newest/newest_flung.py   -> web/bundles/newest_flung.json
"""
import json
import math
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from newest_olmicro import ROOT, get, header  # noqa: E402  (range-read helpers)

REPO, REV = "black-forest-labs/flung-8b", "38e2406e4850e04e78f2032a7ad4c07e57ce81fe"
U = f"https://huggingface.co/{REPO}/resolve/{REV}/model.safetensors"
D, DEPTH, STEPS, T_MIN = 3584, 34, 64, 0.01


def rows(h, off, name, r0, r1):
    """Rows r0..r1 of a BF16 matrix, one contiguous range request."""
    m = h[name]; a, _ = m["data_offsets"]; cols = m["shape"][1]
    raw = get(U, off + a + r0 * cols * 2, off + a + r1 * cols * 2 - 1)
    return torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).float().reshape(r1 - r0, cols)


def vec(h, off, name):
    m = h[name]; a, b = m["data_offsets"]
    return torch.frombuffer(bytearray(get(U, off + a, off + b - 1)), dtype=torch.bfloat16).float()


def sinusoid(t, dim=256):                                   # modeling_flung.sinusoidal_time_embedding
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half) / half)
    args = t.float().unsqueeze(-1) * freqs
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


def embedder(h, off, pre):                                  # MLPEmbedder: out(silu(in(x)))
    W1, b1 = rows(h, off, f"{pre}.in_layer.weight", 0, D), vec(h, off, f"{pre}.in_layer.bias")
    W2, b2 = rows(h, off, f"{pre}.out_layer.weight", 0, D), vec(h, off, f"{pre}.out_layer.bias")
    return lambda t: F.silu(sinusoid(t) @ W1.T + b1) @ W2.T + b2


def main():
    h, off = header(U)
    te, rte = embedder(h, off, "time_embed.mlp"), embedder(h, off, "ref_time_embed.mlp")
    grid = torch.linspace(1.0, T_MIN, STEPS + 1)                       # the sampler's noise levels
    ts = torch.cat([grid, torch.zeros(1)])                             # plus t = 0: clean context tokens
    c = te(ts)                                                         # [66, D]
    dt = (1.0 - T_MIN) / STEPS
    c_ref = c[:-1] + rte((grid - dt).clamp(min=0))                     # flow-map jump to the next level
    out = dict(kind="newest_flung", model=REPO, revision=REV, created="2026-12-04",
               method="weight-only: tensors read over HTTP range requests; the time embedding and adaLN gates "
                      "recomputed exactly from them; the model itself is never run", t=[round(float(x), 4) for x in ts],
               blocks=[])
    sc, scr = F.silu(c), F.silu(c_ref)
    for b in range(DEPTH):
        row = dict(block=b)
        for k, nm in ((1, "attn"), (2, "mlp")):
            G = rows(h, off, f"blocks.{b}.mod{k}.lin.weight", 2 * D, 3 * D)        # gate rows
            g = sc @ G.T                                                           # [66, D]
            rms = g.pow(2).mean(-1).sqrt()
            row[nm] = [round(float(x), 4) for x in rms]
            row[nm + "_sign_flip"] = round(float((torch.sign(g[0]) != torch.sign(g[-2])).float().mean()), 3)
            gr = scr @ G.T
            row[nm + "_flowmap_change"] = round(float((gr - g[:-1]).pow(2).mean().sqrt() / g[:-1].pow(2).mean().sqrt()), 4)
        out["blocks"].append(row)
        print(b, row["attn"][0], row["attn"][-2], row["attn"][-1], row["mlp"][0], row["mlp"][-2], row["mlp"][-1], flush=True)
    # summary: noisy (t=1) vs clean (t=0.01) vs clean context (t=0) write sizes
    S = []
    for r in out["blocks"]:
        for nm in ("attn", "mlp"):
            v = r[nm]
            S.append(dict(block=r["block"], part=nm, noisy=v[0], clean=v[-2], context=v[-1],
                          ratio_noisy_over_clean=round(v[0] / max(v[-2], 1e-6), 3)))
    out["summary"] = S
    out["totals"] = {k: round(sum(s[k] for s in S), 3) for k in ("noisy", "clean", "context")}
    tot = lambda lo, hi, k: sum(s[k] for s in S if lo <= s["block"] < hi)
    out["groups"] = [dict(blocks=[lo, hi - 1], noisy=round(tot(lo, hi, "noisy"), 3), clean=round(tot(lo, hi, "clean"), 3),
                          ratio=round(tot(lo, hi, "noisy") / tot(lo, hi, "clean"), 3), share_of_clean=round(tot(lo, hi, "clean") / out["totals"]["clean"], 3))
                     for lo, hi in ((0, 11), (11, 24), (24, DEPTH))]
    fm = sorted(r[nm + "_flowmap_change"] for r in out["blocks"] for nm in ("attn", "mlp"))
    out["flowmap_change"] = dict(median=fm[len(fm) // 2], max=fm[-1])
    out["skipped"] = [dict(model="Qwen4-35B-A3B copies (about 30 since Dec 4)", why="quantisations, abliterations, LoRAs and merges of a model studied on Dec 4; no new architecture"),
                      dict(model="Gemma-4-E4B, Qwen3.5, Qwen3.8 and gpt-oss fine-tunes", why="fine-tunes and quantisations; same architectures as their bases"),
                      dict(model="small new uploads (DrLuc/seneca-loopedlm-v3-455m, NoMusic/LSLM-1, Lazyshu/PyraLM-50M, TreeLoys/MicroLLM-128M-ru-en)", why="hours old, no model card results or downloads yet; noted, not studied")]
    p = ROOT / "web/bundles/newest_flung.json"
    p.write_text(json.dumps(out, separators=(",", ":")))
    print("wrote", p, out["totals"])


if __name__ == "__main__":
    main()
