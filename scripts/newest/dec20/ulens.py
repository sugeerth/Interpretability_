import sys, torch, json; sys.path.insert(0,'.')
from hdr import get, header, index
r="Qwen/Qwen4-35B-A3B"; idx=index(r)
def raw(n):
    u=f"https://huggingface.co/{r}/resolve/main/{idx[n]}"; h,off=header(u); m=h[n]; a,b=m["data_offsets"]
    return torch.frombuffer(bytearray(get(u,off+a,off+b-1)),dtype=torch.bfloat16).float().reshape(m["shape"])
W=raw("lm_head.weight")
from tokenizers import Tokenizer; T=Tokenizer.from_file("tokenizer.json")
U=torch.load("unbound_dirs.pt")  # 2048 x k global directions
G=torch.load("planes.pt")["trial_010_ref5_th2_kl0.2245"]
out={}
for j in range(4):
    v=U[:,j]; inp=float((G.T@v).norm()**2/v.norm()**2)
    for sgn in (1,-1):
        s=W@(sgn*v); s=(s-s.mean())/s.std(); top=s.topk(25).indices.tolist()
        out[f"dir{j+1}{'+' if sgn>0 else '-'}"]={"in_plane":round(inp,3),"tokens":[T.decode([i]) for i in top]}
        print(j+1,"+" if sgn>0 else "-",round(inp,3),[T.decode([i]) for i in top[:15]])
json.dump(out,open("ulens.json","w"),ensure_ascii=False)
