"""Range-read helpers for Ling-3.3-flash tensors (shared by ling.py and ling_pairs.py)."""
import json, struct, time, urllib.request
import numpy as np
import torch
R = "inclusionAI/Ling-3.3-flash"; U = lambda f: f"https://huggingface.co/{R}/resolve/main/{f}"
def get(u, a, b):
    for k in range(8):
        try: return urllib.request.urlopen(urllib.request.Request(u, headers={"Range": f"bytes={a}-{b}"}), timeout=300).read()
        except Exception: time.sleep(min(60, 2 ** k))
    raise RuntimeError(u)
H = {}
def header(u):
    if u not in H: n = struct.unpack("<Q", get(u, 0, 7))[0]; H[u] = (json.loads(get(u, 8, 7 + n)), 8 + n)
    return H[u]
def opn(u):
    for k in range(8):
        try: return urllib.request.urlopen(u, timeout=120).read()
        except Exception: time.sleep(15 * (k + 1))
idx = json.loads(opn(U("model.safetensors.index.json")))["weight_map"]
def tensor(name):
    f = idx[name]; h, off = header(U(f)); m = h[name]; a, b = m["data_offsets"]; raw = get(U(f), off + a, off + b - 1)
    if m["dtype"] == "BF16": x = (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32)
    elif m["dtype"] == "F32": x = np.frombuffer(raw, np.float32)
    else: raise ValueError(m["dtype"])
    return x.reshape(m["shape"]).copy()
def fp8(name):
    f = idx[name]; h, off = header(U(f)); m = h[name]; a, b = m["data_offsets"]; raw = get(U(f), off + a, off + b - 1)
    assert m["dtype"] == "F8_E4M3"
    return torch.frombuffer(bytearray(raw), dtype=torch.float8_e4m3fn).reshape(m["shape"]).float().numpy()
