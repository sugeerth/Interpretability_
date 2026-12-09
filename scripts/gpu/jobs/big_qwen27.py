# Big model on two T4s: Qwen3.5-27B in 4-bit (NF4) split across both GPUs, read with Qwen-Scope's 27B sparse autoencoders.
# Question: does the 27B model join two facts (city -> state -> capital) that the 2B model knows but rarely joins, and
# if so, is the in-between state carried by autoencoder features that the answer depends on? For misses: does adding
# the state's features back fix the answer?
import gc, json, random, subprocess, sys, time
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "bitsandbytes"], check=False)
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
MODEL, SAE, LAYERS, K = "Qwen/Qwen3.5-27B", "Qwen/SAE-Res-Qwen3.5-27B-W80K-L0_50", [24, 36, 48], 50
HOPS = [("Dallas", "Texas", "Austin"), ("Oakland", "California", "Sacramento"), ("Miami", "Florida", "Tallahassee"), ("Seattle", "Washington", "Olympia"),
        ("Chicago", "Illinois", "Springfield"), ("Buffalo", "New York", "Albany"), ("Detroit", "Michigan", "Lansing"), ("Philadelphia", "Pennsylvania", "Harrisburg"),
        ("Las Vegas", "Nevada", "Carson City"), ("Portland", "Oregon", "Salem"), ("Savannah", "Georgia", "Atlanta"), ("New Orleans", "Louisiana", "Baton Rouge"),
        ("Milwaukee", "Wisconsin", "Madison"), ("Louisville", "Kentucky", "Frankfort"), ("Cleveland", "Ohio", "Columbus"), ("Memphis", "Tennessee", "Nashville"),
        ("Charlotte", "North Carolina", "Raleigh"), ("Birmingham", "Alabama", "Montgomery"), ("Omaha", "Nebraska", "Lincoln"), ("Tucson", "Arizona", "Phoenix"),
        ("Anchorage", "Alaska", "Juneau"), ("Wichita", "Kansas", "Topeka"), ("Burlington", "Vermont", "Montpelier"), ("Fargo", "North Dakota", "Bismarck")]
two = lambda c: f"Fact: the capital of the state containing {c} is"
one = lambda c: f"Fact: {c} is a city in the state of"
cap = lambda s: f"Fact: the capital of {s} is"
t0 = time.time()
tok = AutoTokenizer.from_pretrained(MODEL)
q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
model = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=q, device_map="auto", max_memory={0: "13GiB", 1: "14GiB", "cpu": "24GiB"}, dtype=torch.float16).eval()
res = dict(kind="newest_gpu_big27", date=time.strftime("%Y-%m-%d"), model=MODEL, sae=SAE, quant="4-bit NF4 (bitsandbytes), fp16 compute",
           gpus=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], devices=sorted({str(v) for v in model.hf_device_map.values()}), load_seconds=round(time.time() - t0))
print("loaded", res["devices"], res["load_seconds"], "s", [round(torch.cuda.memory_allocated(i) / 2**30, 1) for i in range(torch.cuda.device_count())], flush=True)
lm = model.model.language_model if hasattr(model.model, "language_model") else model.model
layers = lm.layers; dev0 = next(model.parameters()).device
W_U = model.get_output_embeddings().weight
first = lambda w: tok(" " + w, add_special_tokens=False)["input_ids"][0]
def gen(p, n=6):
    ids = tok(p, return_tensors="pt").to(dev0)
    with torch.no_grad(): o = model.generate(**ids, max_new_tokens=n, do_sample=False)
    return tok.decode(o[0, ids["input_ids"].shape[1]:])
def probs(p, hooks=()):
    ids = tok(p, return_tensors="pt").to(dev0); hs = [layers[l].register_forward_hook(h) for l, h in hooks]
    try:
        with torch.no_grad(): return model(**ids).logits[0, -1].float().softmax(-1).cpu()
    finally:
        for h in hs: h.remove()
hit = lambda t, w: w.lower() in t.lower()
screen = []
for c, s, a in HOPS:
    g2, g1, gc_ = gen(two(c)), gen(one(c)), gen(cap(s)); P = probs(two(c))
    screen.append(dict(city=c, state=s, capital=a, two_hop=hit(g2, a), city_to_state=hit(g1, s), state_to_capital=hit(gc_, a), two_hop_text=g2.strip()[:40],
                       p_capital=round(float(P[first(a)]), 4), p_city=round(float(P[first(c)]), 4)))
    print(screen[-1], flush=True)
res["screen"] = screen
both = [r for r in screen if r["city_to_state"] and r["state_to_capital"]]
res["compositionality"] = dict(both_hops_known=len(both), two_hop_right_given_both=sum(r["two_hop"] for r in both), repeats_city=sum(1 for r in screen if not r["two_hop"] and r["two_hop_text"].lower().startswith(r["city"].lower().split()[0])))
print("screen", res["compositionality"], round(time.time() - t0), "s", flush=True)
emit("newest_gpu_big27", res)

# ---- autoencoder features (on CPU in fp32; the residual stream is small)
saes = {}
for l in LAYERS:
    d = torch.load(hf_hub_download(SAE, f"layer{l}.sae.pt"), map_location="cpu", weights_only=True); saes[l] = {k: v.float() for k, v in d.items()}; del d; gc.collect()
Wu = W_U.detach().float().cpu() if W_U.device.type != "meta" else None
def encode(l, x):
    pre = x @ saes[l]["W_enc"].T + saes[l]["b_enc"]; v, i = pre.topk(K, dim=-1); z = torch.zeros_like(pre); z.scatter_(-1, i, v); return z
def resid(p, l):
    box = {}
    def h(m, a, o): box["x"] = (o[0] if isinstance(o, tuple) else o)[0].detach().float().cpu()
    probs(p, [(l, h)]); return box["x"]
lens_cache = {}
def promotes(l, f, k=10):
    key = (l, f)
    if key not in lens_cache: lens_cache[key] = (saes[l]["W_dec"][:, f] @ Wu.T).topk(k).indices.tolist()
    return lens_cache[key]
def state_feats(l, z, s):
    st = {first(s), tok(s, add_special_tokens=False)["input_ids"][0]}
    out = []
    for pos, f in (z > 0).nonzero().tolist():
        if st & set(promotes(l, f)): out.append((pos, f, float(z[pos, f])))
    return out
def edit_hook(l, edits):                       # edits: list of (pos, direction[d], scale)
    def h(m, a, o):
        x = o[0] if isinstance(o, tuple) else o
        x = x.clone()
        for pos, vec, sc in edits: x[0, pos] += (sc * vec).to(x.device, x.dtype)
        return (x,) + tuple(o[1:]) if isinstance(o, tuple) else x
    return (l, h)
studies, fixes = [], []
right = [r for r in screen if r["two_hop"] and r["city_to_state"]][:8]
wrong = [r for r in screen if not r["two_hop"] and r["city_to_state"] and r["state_to_capital"]][:8]
rng = random.Random(0)
for l in LAYERS:
    for r in right:
        p = two(r["city"]); z = encode(l, resid(p, l)); F = state_feats(l, z, r["state"]); pa = r["p_capital"]
        row = dict(layer=l, city=r["city"], state=r["state"], capital=r["capital"], p_capital=pa, n_state_features=len(F),
                   features=[dict(pos=pos, token=tok.decode([tok(p)["input_ids"][pos]]), feature=f, act=round(a, 3), promotes=[tok.decode([t]) for t in promotes(l, f)[:6]]) for pos, f, a in F[:8]])
        if F:
            P = probs(p, [edit_hook(l, [(pos, saes[l]["W_dec"][:, f], -a) for pos, f, a in F])]); row["p_capital_state_off"] = round(float(P[first(r["capital"])]), 4)
            act = [(pos, f, float(z[pos, f])) for pos, f in (z > 0).nonzero().tolist() if (pos, f) not in {(x[0], x[1]) for x in F}]
            R = rng.sample(act, min(len(F), len(act)))
            P = probs(p, [edit_hook(l, [(pos, saes[l]["W_dec"][:, f], -a) for pos, f, a in R])]); row["p_capital_random_off"] = round(float(P[first(r["capital"])]), 4)
        studies.append(row); print("ablate", {k: v for k, v in row.items() if k != "features"}, flush=True)
    for r in wrong:                             # add the state features read from the one-hop prompt at its last position
        z1 = encode(l, resid(one(r["city"]), l)); F1 = [(f, a) for pos, f, a in state_feats(l, z1[-1:], r["state"])]
        p = two(r["city"]); T = len(tok(p)["input_ids"])
        row = dict(layer=l, city=r["city"], state=r["state"], capital=r["capital"], p_capital=r["p_capital"], p_city=r["p_city"], n_state_features=len(F1))
        for sc in (1.0, 2.0, 4.0):
            if not F1: break
            P = probs(p, [edit_hook(l, [(T - 1, saes[l]["W_dec"][:, f], sc * a) for f, a in F1])])
            row[f"p_capital_x{int(sc)}"] = round(float(P[first(r["capital"])]), 4); row[f"top_x{int(sc)}"] = tok.decode([int(P.argmax())])
        fixes.append(row); print("inject", row, flush=True)
    res["ablations"], res["injections"] = studies, fixes; emit("newest_gpu_big27", res)
res["seconds"] = round(time.time() - t0)
emit("newest_gpu_big27", res)
