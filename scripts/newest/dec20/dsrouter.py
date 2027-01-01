import sys,torch,json; sys.path.insert(0,'.')
import importlib.util
src=open("ds41.py").read().split("EXP = [")[0]; exec(src)
out=[]
for l in [int(x) for x in sys.argv[1:]]:
    p=f"layers.{l}."
    a,b=both(p+"ffn.gate.weight"); d=b-a; U,S,V=torch.linalg.svd(d,full_matrices=False); s2=S**2/(S**2).sum()
    wa,wb=both(p+"attn.wo_b.weight"); Ua,Sa,_=torch.linalg.svd(wb-wa,full_matrices=False)
    sa,sb=both(p+"ffn.shared_experts.w2.weight"); Us,Ss,_=torch.linalg.svd(sb-sa,full_matrices=False)
    r=dict(layer=l,router_top1=round(float(s2[0]),3),router_top2=round(float(s2[:2].sum()),3),
      cos_router_in_vs_attn_out=round(abs(float(V[0]@Ua[:,0])),3),cos_router_in_vs_shared_out=round(abs(float(V[0]@Us[:,0])),3),
      cos_attn_vs_shared=round(abs(float(Ua[:,0]@Us[:,0])),3),
      # rank-1 input projection test: does d ≈ -(W v) v^T ?
      refusal_in_router_plane=round(float((V[:2]@Ua[:,0]).norm()**2),3), router_rel=round(float(d.norm()/a.norm()),4))
    print(r,flush=True); out.append(r)
json.dump(out,open("dsrouter.json","w"))
