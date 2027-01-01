"""Range-read single safetensors tensors from a Hugging Face repo (no full download)."""
import json, struct, time, urllib.request
import numpy as np
def get(u, a, b):
    for k in range(8):
        try: return urllib.request.urlopen(urllib.request.Request(u, headers={"Range": f"bytes={a}-{b}"}), timeout=300).read()
        except Exception: time.sleep(min(60, 2 ** k))
    raise RuntimeError(u)
def opn(u):
    for k in range(8):
        try: return urllib.request.urlopen(u, timeout=120).read()
        except Exception: time.sleep(15 * (k + 1))
    raise RuntimeError(u)
class Repo:
    def __init__(s, repo):
        s.repo, s.H = repo, {}
        s.idx = json.loads(opn(s.url("model.safetensors.index.json")))["weight_map"]
    def url(s, f): return f"https://huggingface.co/{s.repo}/resolve/main/{f}"
    def header(s, f):
        if f not in s.H: u = s.url(f); n = struct.unpack("<Q", get(u, 0, 7))[0]; s.H[f] = (json.loads(get(u, 8, 7 + n)), 8 + n)
        return s.H[f]
    def meta(s, name): f = s.idx[name]; h, off = s.header(f); return h[name]
    def tensor(s, name):
        f = s.idx[name]; h, off = s.header(f); m = h[name]; a, b = m["data_offsets"]; raw = get(s.url(f), off + a, off + b - 1)
        if m["dtype"] == "BF16": x = (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32)
        elif m["dtype"] == "F32": x = np.frombuffer(raw, np.float32)
        elif m["dtype"] == "F16": x = np.frombuffer(raw, np.float16).astype(np.float32)
        else: raise ValueError(f"{name}: {m['dtype']}")
        return x.reshape(m["shape"]).copy()
