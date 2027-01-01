"""One base, four post-trains: NVIDIA-Nemotron-3-Nano-30B-A3B-Base and the Nano instruct model, Cascade 2, Cascade 3 and
Nano Omni Reasoning. Pairwise weight distances and the cosine between their updates from the base, on a fixed sample of
tensors (every 3rd layer: Mamba out_proj, attention o_proj, router, shared-expert down_proj, routed experts 0 and 64 down_proj)."""
import sys, json, itertools, numpy as np
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, '.')
from hdr import get, header, index
M = {"base": ("nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-Base-BF16", ""), "nano": ("nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16", ""),
     "cascade2": ("nvidia/Nemotron-Cascade-2-30B-A3B", ""), "cascade3": ("nvidia/Nemotron-Labs-Cascade-3-30B-A3B", ""),
     "omni": ("nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16", "language_model.")}
IDX = {k: index(r) for k, (r, _) in M.items()}
def load(k, name):
    r, pre = M[k]; n = pre + name; u = f"https://huggingface.co/{r}/resolve/main/{IDX[k][n]}"; h, off = header(u); m = h[n]; a, b = m["data_offsets"]
    buf = get(u, off + a, off + b - 1)
    x = (np.frombuffer(buf, np.uint16).astype(np.uint32) << 16).view(np.float32) if m["dtype"] == "BF16" else np.frombuffer(buf, np.float32)
    return x.astype(np.float32).ravel()
pat = "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME"
names = []
for i in range(0, 52, 3):
    p = f"backbone.layers.{i}.mixer."
    names += {"M": [p + "out_proj.weight"], "*": [p + "o_proj.weight"],
              "E": [p + "gate.weight", p + "shared_experts.down_proj.weight", p + "experts.0.down_proj.weight", p + "experts.64.down_proj.weight"]}[pat[i]]
for i in (5, 12, 19, 26, 33, 42):  # every attention layer
    names.append(f"backbone.layers.{i}.mixer.o_proj.weight")
names = sorted(set(names), key=lambda s: int(s.split(".")[2]))
K = list(M); res = []
for n in names:
    with ThreadPoolExecutor(5) as ex: W = dict(zip(K, ex.map(lambda k: load(k, n), K)))
    b = W["base"]; nb = np.linalg.norm(b); row = dict(name=n, dist={}, cos={})
    for x, y in itertools.combinations(K, 2): row["dist"][f"{x}|{y}"] = round(float(np.linalg.norm(W[x] - W[y]) / nb), 5)
    D = {k: W[k] - b for k in K if k != "base"}
    for x, y in itertools.combinations(D, 2): row["cos"][f"{x}|{y}"] = round(float(D[x] @ D[y] / np.linalg.norm(D[x]) / np.linalg.norm(D[y])), 4)
    res.append(row); print(n.replace("backbone.layers.", "L"), row["dist"], row["cos"], flush=True)
json.dump(dict(models={k: v[0] for k, v in M.items()}, tensors=res), open("family.json", "w")); print("done")
