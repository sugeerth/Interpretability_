"""Layer-0 atlas of Goodfire's QK neurons (Goodfire/Inkling-2-Mini-QK-Neurons), from weights only.
Direct-path approximation: layer 0's attention input for token t is rms(rms(E[t]) * g_embed) * g_attn0 (the short
4-token convolution before attention is ignored, so this is what each neuron reads from the current token alone).
Per neuron: pre-activation a = W x + b over the whole vocabulary; top tokens, and the share of the vocabulary on which it fires.
Pair map: within a head, query neuron a and key neuron b add z_a z_b <d_a, d_b> to the attention score; pairs are ranked by
<d_a, d_b> times the two neurons' mean activation on their top tokens. Reads tiktoken/tokenizer.model as data (base64 ranks)."""
import base64, json, os, struct, sys, time, urllib.request
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "..", "out_dec25", "atlas.json")
G, B = "Goodfire/Inkling-2-Mini-QK-Neurons", "thinkingmachines/Inkling-2-Mini"
def get(u, a, b):
    for k in range(8):
        try: return urllib.request.urlopen(urllib.request.Request(u, headers={"Range": f"bytes={a}-{b}"}), timeout=600).read()
        except Exception: time.sleep(min(60, 2 ** k))
    raise RuntimeError(u)
H = {}
def header(u):
    if u not in H: n = struct.unpack("<Q", get(u, 0, 7))[0]; H[u] = (json.loads(get(u, 8, 7 + n)), 8 + n)
    return H[u]
def tensor(u, name, chunk=64 << 20):
    h, off = header(u); m = h[name]; a, b = m["data_offsets"]; assert m["dtype"] == "BF16"
    buf = b"".join(get(u, off + a + s, off + a + min(b - a, s + chunk) - 1) for s in range(0, b - a, chunk))
    raw = np.frombuffer(buf, dtype=np.uint16).astype(np.uint32) << 16
    return torch.from_numpy(raw.view(np.float32).reshape(m["shape"]).copy())
idx = json.loads(urllib.request.urlopen(f"https://huggingface.co/{B}/resolve/main/model.safetensors.index.json", timeout=60).read())["weight_map"]
bu = lambda k: f"https://huggingface.co/{B}/resolve/main/{idx[k]}"
QU = f"https://huggingface.co/{G}/resolve/main/qk_neurons.safetensors"
tok = {}
for line in urllib.request.urlopen(f"https://huggingface.co/{G}/resolve/main/tiktoken/tokenizer.model", timeout=120).read().decode().splitlines():
    s, r = line.split(); tok[int(r)] = base64.b64decode(s).decode("utf-8", errors="replace")
V = len(tok)
rms = lambda x: x * torch.rsqrt((x * x).mean(-1, keepdim=True) + 1e-6)
E = tensor(bu("model.llm.embed.weight"), "model.llm.embed.weight")[:V]
ge, ga = tensor(bu("model.llm.embed_norm.weight"), "model.llm.embed_norm.weight"), tensor(bu("model.llm.layers.0.attn_norm.weight"), "model.llm.layers.0.attn_norm.weight")
X = rms(rms(E) * ge) * ga; del E
TOPK = 12
def scan(W, b):
    n = W.shape[0]; tv = torch.full((n, TOPK), -1e9); ti = torch.zeros((n, TOPK), dtype=torch.long); fire = torch.zeros(n)
    for s in range(0, V, 8192):
        A = X[s:s + 8192] @ W.T + b                         # [chunk, n]
        fire += (A > 0).sum(0)
        v, i = torch.cat([tv, A.T], 1).topk(TOPK, dim=1); ti = torch.cat([ti, torch.arange(s, s + A.shape[0]).expand(n, -1)], 1).gather(1, i); tv = v
    return tv, ti, fire / V
res = {}
for kind, wn, bn, dn in (("q", "wq", "bq", "dec_q"), ("k", "wk", "bk", "dec_k")):
    W, b, D = tensor(QU, f"layers.0.{wn}"), tensor(QU, f"layers.0.{bn}"), tensor(QU, f"layers.0.{dn}")
    tv, ti, fr = scan(W, b); res[kind] = dict(tv=tv, ti=ti, fire=fr, D=D); print(kind, "scanned", W.shape, flush=True)
nq, nk = res["q"]["D"].shape[0], res["k"]["D"].shape[0]; per = 256; grp = nq // nk
neur = lambda kind, j: dict(id=j, head=j // per, fire=round(float(res[kind]["fire"][j]), 5), top=[tok[int(t)] for t in res[kind]["ti"][j]],
                           act=round(float(res[kind]["tv"][j].clamp(min=0).mean()), 3))
heads = []
for h in range(nq):
    g = h // grp; Dq, Dk = res["q"]["D"][h], res["k"]["D"][g]              # [256,128] each
    aq = res["q"]["tv"][h * per:(h + 1) * per].clamp(min=0).mean(1); ak = res["k"]["tv"][g * per:(g + 1) * per].clamp(min=0).mean(1)
    S = (Dq @ Dk.T) * aq[:, None] * ak[None, :]                            # typical contribution of each (query, key) neuron pair
    v, i = S.flatten().topk(5)
    heads.append(dict(head=h, kv=g, pairs=[dict(score=round(float(x), 3), q=neur("q", h * per + int(j) // per), k=neur("k", g * per + int(j) % per)) for x, j in zip(v, i)],
                      top5_share=round(float(v.clamp(min=0).sum() / S.clamp(min=0).sum()), 4)))
fire = {k: [round(float(x), 4) for x in np.quantile(res[k]["fire"].numpy(), [0.1, 0.5, 0.9])] for k in "qk"}
json.dump(dict(model=G, layer=0, vocab=V, fire_quantiles=fire, heads=heads), open(OUT, "w"), indent=1, ensure_ascii=False)
print("wrote", OUT, fire)
