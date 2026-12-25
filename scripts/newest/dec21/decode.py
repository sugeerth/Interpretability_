import json,math,re,sys
from collections import defaultdict
d=json.load(open(sys.argv[1])); pat=sys.argv[2]
sig=lambda x:1/(1+math.exp(-x))
def sm(v): m=max(v); e=[math.exp(x-m) for x in v]; s=sum(e); return [x/s for x in e]
L=defaultdict(dict)
for k,v in d.items():
    m=re.match(r"layers\.(\d+)\.(attention|ffn)_connection\.",k); m2=re.match(r"layers\.(\d+)\.shortcut_moe_reader",k)
    if m: key=(int(m.group(1)),m.group(2))
    elif m2: key=(int(m2.group(1)),"shortcut")
    else: print("other",k,v["values"]); continue
    f="retention" if "retention" in k else k.split(".")[-1]; L[key][f]=v["values"]
for (l,kind),f in sorted(L.items()):
    r=f.get("read_logit"); w=f.get("write_logit"); t=f.get("retention")
    print(f"{l:2d} {pat[l]} {kind[:5]:5s}", "read",[round(x,2) for x in sm(r)] if r else "", "write",[round(sig(x),3) for x in w] if w else "", "ret",[round(1-0.1*sig(x),4) for x in t] if t else "")
