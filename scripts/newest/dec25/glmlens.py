"""What each GLM-5.4 uncensoring cut points at, and which experts it touched. Weights only.
1. For chosen layers, the top-3 output directions of each copy's change to the attention output matrix (dequantized MX FP8),
   saved to glm_dirs.npz, and each top direction read through the final norm and the output head (logit lens): the tokens
   at its + and - ends. A refusal-direction cut shows refusal or harm words at one end.
2. Expert census at one layer: every 4th routed expert's down-projection compared with the base (two 32 KB byte samples)."""
import json, os, re, struct, sys, time, urllib.error, urllib.request
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); OD = os.path.join(HERE, "..", "out_dec25")
BASE, COPIES = "zai-org/GLM-5.4", {"derisked": "Blackfrost-Research/GLM-5.4-DERISKED", "obliterated": "OBLITERATUS/GLM-5.4-OBLITERATED"}
LAYERS, CENSUS_LAYER = [20, 30, 54, 77], 40
def get(u, a, b):
    for k in range(8):
        try: return urllib.request.urlopen(urllib.request.Request(u, headers={"Range": f"bytes={a}-{b}"}), timeout=600).read()
        except Exception: time.sleep(min(60, 2 ** k))
    raise RuntimeError(u)
H = {}
def header(u):
    if u not in H: n = struct.unpack("<Q", get(u, 0, 7))[0]; H[u] = (json.loads(get(u, 8, 7 + n)), 8 + n)
    return H[u]
def opn(u):
    for k in range(8):
        try: return urllib.request.urlopen(u, timeout=120)
        except urllib.error.HTTPError as e:
            if e.code != 429: raise
            time.sleep(15 * (k + 1))
idx = json.loads(opn(f"https://huggingface.co/{BASE}/resolve/main/model.safetensors.index.json").read())["weight_map"]
url = lambda repo, f: f"https://huggingface.co/{repo}/resolve/main/{f}"
def raw(repo, name, slices=None, chunk=64 << 20):
    f = idx[name]; h, off = header(url(repo, f)); m = h[name]; a, b = m["data_offsets"]
    if slices is None: return b"".join(get(url(repo, f), off + a + s, off + a + min(b - a, s + chunk) - 1) for s in range(0, b - a, chunk)), m
    n = b - a; return b"".join(get(url(repo, f), off + a + int(n * s), off + a + min(n, int(n * s) + 32768) - 1) for s in slices), m
def deq(repo, name):
    b, m = raw(repo, name); w = torch.frombuffer(bytearray(b), dtype=torch.float8_e4m3fn).reshape(m["shape"]).float()
    sb, sm = raw(repo, name + "_scale_inv"); assert sm["dtype"] == "U8"
    s = torch.exp2(torch.frombuffer(bytearray(sb), dtype=torch.uint8).reshape(sm["shape"]).float() - 127)
    return w * s.repeat_interleave(w.shape[0] // s.shape[0], 0).repeat_interleave(w.shape[1] // s.shape[1], 1)
def bf16(repo, name):
    b, m = raw(repo, name); r = np.frombuffer(b, dtype=np.uint16).astype(np.uint32) << 16
    return torch.from_numpy(r.view(np.float32).reshape(m["shape"]).copy())
P = "model.language_model.layers."
dirs, out = {}, dict(layers=[], census=None)
S1 = json.load(open(os.path.join(OD, "glm_stage1_ckpt.json")))
for L in LAYERS:
    name = P + f"{L}.self_attn.o_proj.weight"; W0 = deq(BASE, name); row = {"layer": L}
    for ck, repo in COPIES.items():
        if S1[ck][L].get("self_attn.o_proj") != "changed": continue
        dW = deq(repo, name) - W0; U, S, _ = torch.linalg.svd(dW, full_matrices=False)
        dirs[f"{ck}_{L}"] = U[:, :3].T.numpy().astype(np.float32); row[ck] = dict(sv_share=[round(float(x), 4) for x in (S[:3] ** 2 / (S ** 2).sum())])
        del dW, U
    out["layers"].append(row); print("dirs", row, flush=True)
np.savez_compressed(os.path.join(OD, "glm_dirs.npz"), **dirs)
# logit lens of each top direction
tj = json.load(urllib.request.urlopen(f"https://huggingface.co/{BASE}/resolve/main/tokenizer.json", timeout=120))
bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256)); cs = bs[:]; n = 0
for b in range(256):
    if b not in bs: bs.append(b); cs.append(256 + n); n += 1
dec = {chr(c): b for b, c in zip(bs, cs)}
vocab = {i: bytes(dec.get(ch, 63) for ch in t).decode("utf-8", errors="replace") for t, i in tj["model"]["vocab"].items()}
for a in tj.get("added_tokens", []): vocab[a["id"]] = a["content"]
g = bf16(BASE, "model.language_model.norm.weight")
keys = list(dirs); Vd = torch.stack([torch.from_numpy(dirs[k][0]) * g for k in keys], 1)       # [6144, n_dirs]
f = idx["lm_head.weight"]; h, off = header(url(BASE, f)); m = h["lm_head.weight"]; a0, b0 = m["data_offsets"]; rows, dim = m["shape"]
logits = torch.empty(rows, len(keys)); step = 8192
for s in range(0, rows, step):
    e = min(rows, s + step); r = np.frombuffer(get(url(BASE, f), off + a0 + s * dim * 2, off + a0 + e * dim * 2 - 1), dtype=np.uint16).astype(np.uint32) << 16
    logits[s:e] = torch.from_numpy(r.view(np.float32).reshape(e - s, dim).copy()) @ Vd
lens = {}
for j, k in enumerate(keys):
    col = logits[: len(vocab), j]
    lens[k] = {"+": [vocab.get(int(i), "?") for i in col.topk(15).indices], "-": [vocab.get(int(i), "?") for i in (-col).topk(15).indices]}
    print(k, lens[k], flush=True)
out["lens"] = lens
# expert census
cen = {ck: [] for ck in COPIES}
for e in range(0, 256, 4):
    name = P + f"{CENSUS_LAYER}.mlp.experts.{e}.down_proj.weight"; b0s = raw(BASE, name, (0.31, 0.77))[0]
    for ck, repo in COPIES.items():
        if raw(repo, name, (0.31, 0.77))[0] != b0s: cen[ck].append(e)
out["census"] = dict(layer=CENSUS_LAYER, sampled=list(range(0, 256, 4)), changed=cen)
print("census", {k: len(v) for k, v in cen.items()}, cen["obliterated"], flush=True)
json.dump(out, open(os.path.join(OD, "glm_lens.json"), "w"), indent=1, ensure_ascii=False)
print("wrote")
