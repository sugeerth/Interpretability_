"""Pascal Mini Base (Aspas Labs, 1.1B looped MoE): reimplemented from the technical report's equations (2)-(5) and run
on CPU; no repository code is run (it ships none). Prelude 2 dense blocks -> core of 4 MoE blocks run twice (shared
attention, norms and experts; a separate router per pass; u_r = h_r + alpha_r h0 + e_r) -> coda 2 dense blocks -> tied head.
Validation: bits per byte against the report's own numbers (two passes vs one).
Question: the second pass has its own router over the same 34 experts. On real text, does it pick different experts,
and what does it cost to make it reuse the first pass's choices (an intervention)?
Usage: python pascal.py <model.safetensors> <tokenizer.json> <wiki_pt.json> <wiki_en.json> [max_tokens]"""
import json, math, os, sys, time
import torch, torch.nn.functional as F
from safetensors.torch import load_file
from tokenizers import Tokenizer
torch.set_grad_enabled(False); torch.manual_seed(0)
MP, TP, PT, EN = sys.argv[1:5]; T = int(sys.argv[5]) if len(sys.argv) > 5 else 512
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "out_dec29", "pascal.json")
W = load_file(MP); tok = Tokenizer.from_file(TP)
D, NH, NKV, HD, E, K = 1536, 12, 4, 128, 34, 2
def rms(x, g): return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * g
def rope(x, theta=500000.0):
    t = x.shape[-2]; inv = 1.0 / theta ** (torch.arange(0, HD, 2).float() / HD); f = torch.outer(torch.arange(t).float(), inv)
    c, s = torch.cat([f.cos()] * 2, -1), torch.cat([f.sin()] * 2, -1); x1, x2 = x[..., :HD // 2], x[..., HD // 2:]
    return x * c + torch.cat([-x2, x1], -1) * s
def attn(x, p):
    t = x.shape[0]; q = (x @ W[p + "q_proj.weight"].T).view(t, NH, HD).transpose(0, 1); k = (x @ W[p + "k_proj.weight"].T).view(t, NKV, HD).transpose(0, 1)
    v = (x @ W[p + "v_proj.weight"].T).view(t, NKV, HD).transpose(0, 1); q, k = rope(q), rope(k)
    k, v = k.repeat_interleave(NH // NKV, 0), v.repeat_interleave(NH // NKV, 0)
    return F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(0, 1).reshape(t, D) @ W[p + "o_proj.weight"].T
def swiglu(x, gu, down):  # gu: [x -> 2f]; first half gate, second half up
    a, b = gu.chunk(2, -1); return (F.silu(a) * b) @ down
def dense(x, p): return swiglu(None, x @ W[p + "gate_up.weight"].T, W[p + "down.weight"].T)
ROUTERS = [[W[f"core.blocks.{i}.ffn.router.weight"] for i in range(4)], [W[f"core.pass_params.0.{i}.router.weight"] for i in range(4)]]
def moe(x, i, r, mode, log):
    s = (x.float() @ ROUTERS[r][i].T); p = s.softmax(-1)
    if mode == "random": idx = torch.stack([torch.randperm(E)[:K] for _ in range(x.shape[0])])
    elif mode == "forced": idx = log[("idx", 0, i)]
    else: idx = p.topk(K, -1).indices
    g = p.gather(-1, idx); g = g / g.sum(-1, keepdim=True)
    if mode == "forced": g = log[("g", 0, i)]
    log[("idx", r, i)], log[("g", r, i)] = idx, g
    out = torch.zeros_like(x); wgu, wd = W[f"core.blocks.{i}.ffn.experts.w_gate_up"], W[f"core.blocks.{i}.ffn.experts.w_down"]
    for e in idx.unique().tolist():
        m = (idx == e); rows = m.any(-1).nonzero().squeeze(-1); ge = (g * m).sum(-1)[rows]
        out[rows] += ge[:, None] * swiglu(None, x[rows] @ wgu[e], wd[e])
    sp = f"core.blocks.{i}.ffn.shared."; return out + swiglu(None, x @ W[sp + "gate_up.weight"].T, W[sp + "down.weight"].T)
def block(x, p, ffn):
    y = x + attn(rms(x, W[p + "attn_norm.weight"]), p + "attn."); return y + ffn(rms(y, W[p + "ffn_norm.weight"]))
def forward(ids, passes=2, p2="own"):
    """p2: own = pass 2 uses its own router; reuse = pass 2 uses pass 1's router; forced = pass 2 runs pass 1's exact
    experts and weights; random = pass 2 picks 2 random experts per token."""
    x = W["embed.weight"][ids]
    for j in range(2): x = block(x, f"prelude.{j}.", lambda z, j=j: dense(z, f"prelude.{j}.ffn."))
    h0, h, log = x, torch.zeros_like(x), {}
    for r in range(passes):
        u = h + W["core.alpha"][r] * h0 + W["core.loop_embed"][r]
        rr, mode = (r, "top") if r == 0 or p2 == "own" else ((0, "top") if p2 == "reuse" else (1, p2))
        for i in range(4): u = block(u, f"core.blocks.{i}.", lambda z, i=i: moe(z, i, rr, mode, log))
        h = u
    for j in range(2): h = block(h, f"coda.{j}.", lambda z, j=j: dense(z, f"coda.{j}.ffn."))
    return rms(h, W["final_norm.weight"]) @ W["embed.weight"].T, log
docs = [("pt", d) for d in json.load(open(PT))] + [("en", d) for d in json.load(open(EN))]
VAR = ["two_passes", "one_pass", "reuse_router", "random_pass2"]
acc = {l: {v: [0.0, 0] for v in VAR} for l in ("pt", "en")}; nbytes = {"pt": 0, "en": 0}
ov = {l: [[0, 0] for _ in range(4)] for l in ("pt", "en")}; use = torch.zeros(2, 4, E); t0 = time.time()
for n, (lang, d) in enumerate(docs):
    ids = tok.encode(d["text"], add_special_tokens=False).ids[:T]; it = torch.tensor(ids)
    nbytes[lang] += len(tok.decode(ids[1:]).encode("utf-8"))
    for v in VAR:
        lg, log = forward(it, passes=1 if v == "one_pass" else 2, p2={"reuse_router": "reuse", "random_pass2": "random"}.get(v, "own"))
        nll = F.cross_entropy(lg[:-1].float(), it[1:], reduction="sum").item(); acc[lang][v][0] += nll; acc[lang][v][1] += len(ids) - 1
        if v == "two_passes":
            for i in range(4):
                a, b = log[("idx", 0, i)], log[("idx", 1, i)]; ov[lang][i][0] += (a[:, :, None] == b[:, None, :]).sum().item(); ov[lang][i][1] += a.shape[0]
                for r in range(2): use[r, i] += torch.bincount(log[("idx", r, i)].flatten(), minlength=E).float()
    print(n, lang, d["title"][:30], {v: round(acc[lang][v][0] / acc[lang][v][1], 3) for v in VAR}, f"{time.time() - t0:.0f}s", flush=True)
res = dict(model="aspaslabs/pascal-mini-base", tokens_per_doc=T, docs={l: sum(1 for x in docs if x[0] == l) for l in ("pt", "en")},
    alpha=[round(float(a), 4) for a in W["core.alpha"]], loop_embed_norm=[round(float(x), 3) for x in W["core.loop_embed"].norm(dim=-1)],
    nats={l: {v: acc[l][v][0] / acc[l][v][1] for v in VAR} for l in acc},
    bpb={l: {v: acc[l][v][0] / math.log(2) / nbytes[l] for v in VAR} for l in acc},
    overlap={l: [ov[l][i][0] / ov[l][i][1] for i in range(4)] for l in ov}, overlap_chance=K * K / E,
    usage=use.tolist(), report_bpb={"pt": {"two": 0.885, "one": 1.246}, "en": {"two": 1.074, "one": 1.428}})
json.dump(res, open(OUT, "w"), indent=1); print(json.dumps({k: res[k] for k in ("alpha", "nats", "bpb", "overlap")}, indent=1))
