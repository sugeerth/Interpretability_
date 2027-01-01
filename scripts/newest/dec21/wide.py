import sys, json, torch, re; sys.path.insert(0, '.')
from hdr import get, header
R = sys.argv[1]; IX = json.load(open(sys.argv[2]))["weight_map"]; OUT = sys.argv[3]
DT = {"BF16": torch.bfloat16, "F32": torch.float32}
def raw(n):
    u = f"https://huggingface.co/{R}/resolve/main/{IX[n]}"; h, off = header(u); m = h[n]; a, b = m["data_offsets"]
    return torch.frombuffer(bytearray(get(u, off + a, off + b - 1)), dtype=DT[m["dtype"]]).float().reshape(m["shape"]), m["dtype"], m["shape"]
names = sorted([k for k in IX if re.search(r"(connection\.|shortcut_moe_reader|wide_residual_readout)", k)], key=lambda k: (int(re.search(r"layers\.(\d+)", k).group(1)) if "layers." in k else 999, k))
out = {}
for n in names:
    t, dt, sh = raw(n); out[n] = dict(dtype=dt, shape=sh, values=[round(float(x), 5) for x in t.flatten()])
    print(n, dt, sh, out[n]["values"][:8], flush=True)
json.dump(out, open(OUT, "w"))
