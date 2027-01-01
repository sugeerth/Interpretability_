"""Logit lens of every saved GLM-5.4 cut direction (glm_dirs.npz: top-3 output directions of each copy's attention-output
change per layer, from glmlens.py), through the final norm and the output head. Writes glm_lens_all.json. Weights only."""
import json, os, struct, time, urllib.request
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); OD = os.path.join(HERE, "..", "out_dec25"); BASE = "zai-org/GLM-5.4"
def get(u, a, b):
    for k in range(8):
        try: return urllib.request.urlopen(urllib.request.Request(u, headers={"Range": f"bytes={a}-{b}"}), timeout=600).read()
        except Exception: time.sleep(min(60, 2 ** k))
    raise RuntimeError(u)
def header(u): n = struct.unpack("<Q", get(u, 0, 7))[0]; return json.loads(get(u, 8, 7 + n)), 8 + n
idx = json.load(urllib.request.urlopen(f"https://huggingface.co/{BASE}/resolve/main/model.safetensors.index.json", timeout=120))["weight_map"]
url = lambda f: f"https://huggingface.co/{BASE}/resolve/main/{f}"
tj = json.load(urllib.request.urlopen(f"https://huggingface.co/{BASE}/resolve/main/tokenizer.json", timeout=120))
bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256)); cs = bs[:]; n = 0
for b in range(256):
    if b not in bs: bs.append(b); cs.append(256 + n); n += 1
dec = {chr(c): b for b, c in zip(bs, cs)}
vocab = {i: bytes(dec.get(ch, 63) for ch in t).decode("utf-8", errors="replace") for t, i in tj["model"]["vocab"].items()}
f = idx["model.language_model.norm.weight"]; h, off = header(url(f)); m = h["model.language_model.norm.weight"]; a, b = m["data_offsets"]
g = torch.from_numpy((np.frombuffer(get(url(f), off + a, off + b - 1), dtype=np.uint16).astype(np.uint32) << 16).view(np.float32).copy())
Z = np.load(os.path.join(OD, "glm_dirs.npz")); keys = [(k, j) for k in sorted(Z.files) for j in range(Z[k].shape[0])]
Vd = torch.stack([torch.from_numpy(Z[k][j]) * g for k, j in keys], 1)
f = idx["lm_head.weight"]; h, off = header(url(f)); m = h["lm_head.weight"]; a0, _ = m["data_offsets"]; rows, dim = m["shape"]
logits = torch.empty(rows, len(keys))
for s in range(0, rows, 8192):
    e = min(rows, s + 8192); r = np.frombuffer(get(url(f), off + a0 + s * dim * 2, off + a0 + e * dim * 2 - 1), dtype=np.uint16).astype(np.uint32) << 16
    logits[s:e] = torch.from_numpy(r.view(np.float32).reshape(e - s, dim).copy()) @ Vd
out = {}
for c, (k, j) in enumerate(keys):
    col = logits[: len(vocab), c]
    out.setdefault(k, []).append({"+": [vocab[int(i)] for i in col.topk(15).indices], "-": [vocab[int(i)] for i in (-col).topk(15).indices]})
    print(k, j, out[k][-1]["+"][:8], "|", out[k][-1]["-"][:8], flush=True)
json.dump(out, open(os.path.join(OD, "glm_lens_all.json"), "w"), indent=1, ensure_ascii=False); print("wrote")
