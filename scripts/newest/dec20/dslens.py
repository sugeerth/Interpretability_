import sys, torch, json; sys.path.insert(0,'.')
from hdr import get, header, index
r="deepseek-ai/DeepSeek-V4.1-Flash-1214"; idx=index(r)
def meta(n):
    u=f"https://huggingface.co/{r}/resolve/main/{idx[n]}"; h,off=header(u); m=h[n]; return u,off+m["data_offsets"][0],m["shape"]
def bf(raw,shape): return torch.frombuffer(bytearray(raw),dtype=torch.bfloat16).float().reshape(shape)
u,o,sh=meta("norm.weight"); g=bf(get(u,o,o+2*sh[0]-1),sh)
U=torch.load("ds41_dirs.pt")["U"][:,:4]
V=torch.cat([U,-U],1)*g[:,None]           # 8 probe vectors, final-norm gain folded in
u,o,(n,h)=meta("head.weight"); C=8192; S=[]
for a in range(0,n,C):
    b=min(n,a+C); S.append(bf(get(u,o+a*h*2,o+b*h*2-1),(b-a,h))@V)
S=torch.cat(S); S=(S-S.mean(0))/S.std(0)
from tokenizers import Tokenizer; T=Tokenizer.from_file("ds_tokenizer.json"); out={}
for c in range(8):
    j,sg=c%4,("+" if c<4 else "-"); top=S[:,c].topk(25).indices.tolist()
    out[f"dir{j+1}{sg}"]=[T.decode([i]) for i in top]; print(j+1,sg,out[f"dir{j+1}{sg}"][:15],flush=True)
json.dump(out,open("dslens.json","w"),ensure_ascii=False); print("done")
