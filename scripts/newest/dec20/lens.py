import sys, torch, json; sys.path.insert(0, '.')
from hdr import get, header, index
from transformers import AutoTokenizer
r = "Qwen/Qwen4-35B-A3B"; idx = index(r)
norms = [k for k in idx if "language_model" in k and "layers." not in k and k.endswith("norm.weight")]; print(norms)
def raw(n):
    u = f"https://huggingface.co/{r}/resolve/main/{idx[n]}"; h, off = header(u); m = h[n]; a, b = m["data_offsets"]
    return torch.frombuffer(bytearray(get(u, off + a, off + b - 1)), dtype=torch.bfloat16).float().reshape(m["shape"])
W = raw("lm_head.weight"); g = torch.ones(W.shape[1])  # no single final-norm gain: the model merges 4 hyper-connection streams first
from tokenizers import Tokenizer; _t = Tokenizer.from_file("tokenizer.json")
class tok:
    decode = staticmethod(lambda ids: _t.decode(ids))
P = torch.load("planes.pt"); G = P["trial_010_ref5_th2_kl0.2245"]
out = {}
for t, Gt in P.items():
    out[t] = {}
    for j in range(2):
        v = Gt[:, j]
        for sgn in (1, -1):
            s = (W * g) @ (sgn * v); s = (s - s.mean()) / s.std()
            top = s.topk(25).indices.tolist()
            out[t][f"dir{j+1}{'+' if sgn > 0 else '-'}"] = [tok.decode([i]) for i in top]
    print(t); [print("  ", k, v[:15]) for k, v in out[t].items()]
json.dump(out, open("lens.json", "w"), ensure_ascii=False)
