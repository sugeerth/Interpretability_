import json,struct,urllib.request,time,re,sys
def get(u,a,b):
    for k in range(5):
        try: return urllib.request.urlopen(urllib.request.Request(u,headers={"Range":f"bytes={a}-{b}"}),timeout=120).read()
        except Exception: time.sleep(2**k)
    raise RuntimeError(u)
H={}
def header(u):
    if u not in H:
        n=struct.unpack("<Q",get(u,0,7))[0]; H[u]=(json.loads(get(u,8,7+n)),8+n)
    return H[u]
def index(repo):
    try: return json.loads(urllib.request.urlopen(f"https://huggingface.co/{repo}/resolve/main/model.safetensors.index.json",timeout=60).read())["weight_map"]
    except Exception as e: print(repo,"no index",e); return {}
