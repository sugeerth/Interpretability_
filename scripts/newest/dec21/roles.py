import json,math,re,sys,statistics as st
from collections import defaultdict
sig=lambda x:1/(1+math.exp(-x))
def sm(v): m=max(v); e=[math.exp(x-m) for x in v]; s=sum(e); return [x/s for x in e]
def roles(path, n):
    d=json.load(open(path)); B=defaultdict(dict)
    for k,v in d.items():
        m=re.match(r"layers\.(\d+)\.(attention|ffn)_connection\.",k) or re.match(r"layers\.(\d+)\.(shortcut)_moe_reader",k)
        if m: B[(int(m.group(1)),m.group(2))]["retention" if "retention" in k else k.split(".")[-1]]=v["values"]
    blocks=[dict(layer=l,kind=k,read=f.get("read_logit"),write=f.get("write_logit"),ret=f.get("retention")) for (l,k),f in sorted(B.items())]
    mid=[b for b in blocks if b["kind"]!="shortcut" and 3<=b["layer"]<n/2]
    dom=[max(range(3),key=lambda i:b["read"][i]) for b in mid]
    ro=d["wide_residual_readout.read_logit"]["values"]
    work=max(range(3),key=dom.count)
    ret=[st.median([1-0.1*sig(b["ret"][i]) for b in blocks if b["ret"] and b["layer"]<n/2]) for i in range(3)]
    ret2=[st.median([1-0.1*sig(b["ret"][i]) for b in blocks if b["ret"] and b["layer"]>=n/2]) for i in range(3)]
    sh=[b for b in blocks if b["kind"]=="shortcut"]; shdom=[max(range(3),key=lambda i:b["read"][i]) for b in sh]
    return dict(n_layers=n, blocks=blocks, readout_logit=ro, readout_softmax=[round(x,3) for x in sm(ro)],
        first_half_dominant_read=[dom.count(i) for i in range(3)], n_first_half=len(dom), work_stream=work,
        readout_rank_of_work=sorted(range(3),key=lambda i:ro[i]).index(work),
        retention_first_half=[round(x,4) for x in ret], retention_second_half=[round(x,4) for x in ret2],
        shortcut_dominant_read=[shdom.count(i) for i in range(3)])
o={"nano":roles("nano_wide.json",72),"flash":roles("flash_wide.json",92)}
for k,v in o.items(): print(k,{a:b for a,b in v.items() if a!="blocks"})
json.dump(o,open("wide_roles.json","w"))
