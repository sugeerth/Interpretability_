import sys,json,numpy as np,torch; sys.path.insert(0,'.')
from hdr import *
B,O="MoonshotAI/Kimi-K3.1-Pro","OBLITERATUS/Kimi-K3.1-Pro-OBLITERATED"
ib,io=index(B),index(O)
def rows(repo,ix,k,n=64):
    u=f"https://huggingface.co/{repo}/resolve/main/{ix[k]}"; h,off=header(u); m=h[k]
    a,b=m["data_offsets"]; sh=m["shape"]; dt=m["dtype"]; es={"BF16":2,"F32":4,"U8":1}[dt]
    rl=(int(np.prod(sh[1:])) if len(sh)>1 else 1)*es; nb=min(b-a, n*rl) if len(sh)>1 else b-a
    raw=get(u,off+a,off+a+nb-1)
    if dt=="BF16": return torch.frombuffer(bytearray(raw),dtype=torch.bfloat16).float().view(-1,*sh[1:]) if len(sh)>1 else torch.frombuffer(bytearray(raw),dtype=torch.bfloat16).float()
    if dt=="F32": return torch.frombuffer(bytearray(raw),dtype=torch.float32)
    return torch.frombuffer(bytearray(raw),dtype=torch.uint8).float()
P="language_model.model.layers.%d."
parts={"o_proj":"self_attn.o_proj.weight","shared_down":"block_sparse_moe.shared_experts.down_proj.weight","routed_up":"block_sparse_moe.routed_expert_up_proj.weight","gate":"block_sparse_moe.gate.weight","bias":"block_sparse_moe.gate.e_score_correction_bias","q_proj":"self_attn.q_proj.weight","exp0_w2":"block_sparse_moe.experts.0.w2.weight_packed","in_norm":"input_layernorm.weight"}
RES=[]
for L in [int(x) for x in sys.argv[1:]]:
    out={"layer":L}
    for p,s in parts.items():
        k=P%L+s
        if k not in ib: continue
        a,b=rows(B,ib,k),rows(O,io,k)
        d=(b-a); out[p]=round(float(d.norm()/a.norm()),5)
        if p in("o_proj","shared_down","routed_up") and d.norm()>0:
            S=torch.linalg.svdvals(d); out[p+"_top1"]=round(float(S[0]**2/(S**2).sum()),3)
    print(L,out,flush=True); RES.append(out)
if RES: json.dump(RES,open("kimi_screen.json","w"))
