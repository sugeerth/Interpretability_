# Multi-GPU job: two-hop reasoning in Qwen3.5-2B (hybrid Gated DeltaNet), screened with vLLM, traced with statetrace
# attribution graphs, and tested with Prism's own transcoder-feature interventions.
import gc, json, os, random, subprocess, sys, textwrap, time
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL, TC = "Qwen/Qwen3.5-2B", "Fealtyy/statetrace-qwen3.5-2b-transcoders"
HOPS = [("Dallas", "Texas", "Austin"), ("Oakland", "California", "Sacramento"), ("Miami", "Florida", "Tallahassee"), ("Seattle", "Washington", "Olympia"),
        ("Chicago", "Illinois", "Springfield"), ("Buffalo", "New York", "Albany"), ("Detroit", "Michigan", "Lansing"), ("Philadelphia", "Pennsylvania", "Harrisburg"),
        ("Las Vegas", "Nevada", "Carson City"), ("Portland", "Oregon", "Salem"), ("Savannah", "Georgia", "Atlanta"), ("New Orleans", "Louisiana", "Baton Rouge"),
        ("Milwaukee", "Wisconsin", "Madison"), ("Louisville", "Kentucky", "Frankfort"), ("Cleveland", "Ohio", "Columbus"), ("Memphis", "Tennessee", "Nashville"),
        ("Charlotte", "North Carolina", "Raleigh"), ("Birmingham", "Alabama", "Montgomery"), ("Omaha", "Nebraska", "Lincoln"), ("Tucson", "Arizona", "Phoenix"),
        ("Anchorage", "Alaska", "Juneau"), ("Wichita", "Kansas", "Topeka"), ("Burlington", "Vermont", "Montpelier"), ("Fargo", "North Dakota", "Bismarck")]
two = lambda c: f"Fact: the capital of the state containing {c} is"
one = lambda c: f"Fact: {c} is a city in the state of"
cap = lambda s: f"Fact: the capital of {s} is"
res = dict(kind="newest_gpu_attribution", date=time.strftime("%Y-%m-%d"), model=MODEL, transcoders=TC, gpus=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])

# ---- A. vLLM screen in an isolated environment, tensor-parallel over every GPU
VL = r'''
import json, sys, torch
from vllm import LLM, SamplingParams
ps = json.load(open("/kaggle/working/vl_in.json"))
llm = LLM(model="%s", dtype="half", tensor_parallel_size=torch.cuda.device_count(), gpu_memory_utilization=0.85, max_model_len=512, enforce_eager=True)
g = llm.generate(ps, SamplingParams(temperature=0, max_tokens=6))
s = llm.generate(ps, SamplingParams(temperature=0.8, n=16, max_tokens=6, seed=0))
json.dump(dict(greedy=[o.outputs[0].text for o in g], samples=[[c.text for c in o.outputs] for o in s]), open("/kaggle/working/vl_out.json", "w"))
''' % MODEL
prompts = [p for c, s, a in HOPS for p in (two(c), one(c), cap(s))]
json.dump(prompts, open("/kaggle/working/vl_in.json", "w"))
t0 = time.time()
try:
    if not os.path.exists("/kaggle/working/vv/bin/python"):
        subprocess.run([sys.executable, "-m", "venv", "/kaggle/working/vv"], check=True)
    r = subprocess.run(["/kaggle/working/vv/bin/pip", "install", "-q", "vllm"], capture_output=True, text=True)
    open("/kaggle/working/vl.py", "w").write(VL)
    r = subprocess.run(["/kaggle/working/vv/bin/python", "/kaggle/working/vl.py"], capture_output=True, text=True, timeout=3600)
    vl = json.load(open("/kaggle/working/vl_out.json")); res["screen_engine"] = "vllm (tensor parallel over %d GPUs)" % torch.cuda.device_count()
except Exception as e:
    tail = (getattr(e, "stderr", "") or "") if not isinstance(e, FileNotFoundError) else ""
    res["vllm_error"] = (f"{type(e).__name__}: {str(e)[:200]} " + (r.stderr[-1500:] if 'r' in dir() and r.stderr else ""))[:2000]
    vl = None
print("vllm", "ok" if vl else res.get("vllm_error", "")[:600], round(time.time() - t0), "s", flush=True)
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32).to("cuda:0").eval()
if vl is None:                                               # fallback: plain greedy decoding with transformers
    res["screen_engine"] = "transformers greedy (vLLM unavailable)"
    outs = []
    for p in prompts:
        ids = tok(p, return_tensors="pt").to("cuda:0")
        with torch.no_grad(): o = model.generate(**ids, max_new_tokens=6, do_sample=False)
        outs.append(tok.decode(o[0, ids["input_ids"].shape[1]:]))
    vl = dict(greedy=outs, samples=None)
hit = lambda text, w: w.lower() in text.lower()
screen = []
for i, (c, s, a) in enumerate(HOPS):
    g2, g1, gc_ = vl["greedy"][3 * i: 3 * i + 3]
    row = dict(city=c, state=s, capital=a, two_hop=hit(g2, a), city_to_state=hit(g1, s), state_to_capital=hit(gc_, a), two_hop_text=g2.strip()[:40])
    if vl.get("samples"):
        row["two_hop_consistency"] = round(sum(hit(t, a) for t in vl["samples"][3 * i]) / len(vl["samples"][3 * i]), 3)
    screen.append(row)
res["screen"] = screen
both = [r for r in screen if r["city_to_state"] and r["state_to_capital"]]
res["compositionality"] = dict(both_hops_known=len(both), two_hop_right_given_both=sum(r["two_hop"] for r in both))
print("screen", res["compositionality"], flush=True)
emit("newest_gpu_attribution", res)
keep = [r for r in screen if r["two_hop"] and r["city_to_state"]][:6]

# ---- B. transcoder features (on GPU 1) and Prism's own interventions on the HF model (GPU 0)
dev2 = "cuda:1" if torch.cuda.device_count() > 1 else "cuda:0"
lm = model.model.language_model if hasattr(model.model, "language_model") else model.model
layers = lm.layers; L = len(layers)
tcs = []
for l in range(L):
    f = hf_hub_download(TC, f"layer_{l}.safetensors")
    with safe_open(f, "pt") as s:
        d = {k: s.get_tensor(k).to(dev2) for k in s.keys()}
    tcs.append(d)
thr_key = next(k for k in tcs[0] if "threshold" in k)
W_U = model.get_output_embeddings().weight.detach().to(dev2)
def lens_tokens(l, f, k=10):
    return [tok.decode([t]) for t in (tcs[l]["W_dec"][f] @ W_U.T).topk(k).indices.tolist()]
def mlp_inputs(prompt):
    ins, hs = {}, []
    for l in range(L):
        hs.append(layers[l].mlp.register_forward_pre_hook(lambda m, a, l=l: ins.__setitem__(l, a[0].detach())))
    ids = tok(prompt, return_tensors="pt").to("cuda:0")
    try:
        with torch.no_grad(): out = model(**ids)
    finally:
        for h in hs: h.remove()
    return ids, out.logits[0, -1].float().softmax(-1), ins
def acts(l, x):
    d = tcs[l]; pre = x.to(dev2) @ d["W_enc"].T + d["b_enc"]
    return pre * (pre > d[thr_key])
def run_with(prompt, edits):                                 # edits: {(layer, pos): {feature: new_value}}
    ids, _, ins = mlp_inputs(prompt)
    hs = []
    for l in sorted({l for l, _ in edits}):
        def hook(m, a, out, l=l):
            out = out.clone()
            for (ll, pos), fv in edits.items():
                if ll != l: continue
                a0 = acts(l, ins[l][0, pos])
                for f, v in fv.items():
                    out[0, pos] += ((v - a0[f]) * tcs[l]["W_dec"][f]).to(out.device, out.dtype)
            return out
        hs.append(layers[l].mlp.register_forward_hook(hook))
    try:
        with torch.no_grad(): o = model(**ids)
    finally:
        for h in hs: h.remove()
    return o.logits[0, -1].float().softmax(-1)
first = lambda w: tok(" " + w, add_special_tokens=False)["input_ids"][0]
studies = []
for r in keep:
    c, s, a = r["city"], r["state"], r["capital"]
    p = two(c); ids, p0, ins = mlp_inputs(p); T = ids["input_ids"].shape[1]
    stoks = {first(s), tok(s, add_special_tokens=False)["input_ids"][0]}
    inter, active = [], []
    for l in range(L):
        A = acts(l, ins[l][0])                                   # [T, F]
        for pos, f in (A > 0).nonzero().tolist():
            active.append((l, pos, f))
            top = (tcs[l]["W_dec"][f] @ W_U.T).topk(10).indices.tolist()
            if stoks & set(top):
                inter.append(dict(layer=l, pos=pos, token=tok.decode([ids["input_ids"][0, pos]]), feature=f, act=round(float(A[pos, f]), 3), promotes=lens_tokens(l, f, 6)))
    pa = float(p0[first(a)])
    abl = run_with(p, {(i["layer"], i["pos"]): {i["feature"]: 0.0} for i in inter}) if inter else None
    rnd = random.Random(0).sample([x for x in active if not any(x == (i["layer"], i["pos"], i["feature"]) for i in inter)], min(len(inter), len(active))) if inter else []
    ctl = run_with(p, {(l, pos): {f: 0.0} for l, pos, f in rnd}) if rnd else None
    row = dict(prompt=p, answer=a, intermediate=s, p_answer=round(pa, 4), n_active=len(active), state_features=inter[:12], n_state_features=len(inter),
               p_answer_state_ablated=round(float(abl[first(a)]), 4) if abl is not None else None, p_answer_random_ablated=round(float(ctl[first(a)]), 4) if ctl is not None else None)
    other = next((o for o in HOPS if o[1] != s), None)            # swap: inject another state's features from its own one-hop prompt
    if inter and other:
        _, _, ins2 = mlp_inputs(one(other[0])); edits = {}
        for i in inter: edits.setdefault((i["layer"], i["pos"]), {})[i["feature"]] = 0.0
        stoks2 = {first(other[1]), tok(other[1], add_special_tokens=False)["input_ids"][0]}
        for l in range(L):
            A2 = acts(l, ins2[l][0, -1])
            for f in (A2 > 0).nonzero().flatten().tolist():
                if stoks2 & set((tcs[l]["W_dec"][f] @ W_U.T).topk(10).indices.tolist()):
                    edits.setdefault((l, T - 1), {})[f] = float(A2[f]) * 2.0
        sw = run_with(p, edits)
        row["swap"] = dict(to_state=other[1], to_capital=other[2], p_answer=round(float(sw[first(a)]), 4), p_new_capital=round(float(sw[first(other[2])]), 4),
                           p_new_capital_before=round(float(p0[first(other[2])]), 4), top_after=tok.decode([int(sw.argmax())]))
    studies.append(row)
    print(c, "state features", len(inter), "p", round(pa, 3), "ablate", row["p_answer_state_ablated"], "random", row["p_answer_random_ablated"], "swap", row.get("swap"), flush=True)
    res["interventions"] = studies; emit("newest_gpu_attribution", res)
del model, tcs; gc.collect(); torch.cuda.empty_cache()

# ---- C. statetrace attribution graphs (exact through the recurrent state)
try:
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "git+https://github.com/Madhav-Bhanushali/statetrace"], capture_output=True, text=True)
    from statetrace.replacement import ReplacementModel
    from statetrace.attribution import attribute
    rm = ReplacementModel.from_pretrained(MODEL, TC, local_files_only=False); rm.prepend_special = False
    graphs = []
    for rr in keep[:4]:
        g = attribute(two(rr["city"]), rm, max_feature_nodes=4096)
        info = dict(prompt=two(rr["city"]))
        try:
            from circuit_tracer.graph import compute_graph_scores, prune_graph
        except Exception:
            compute_graph_scores = prune_graph = None
        for mod in ("statetrace.graph", "statetrace.utils"):
            try:
                mm = __import__(mod, fromlist=["x"]); compute_graph_scores = getattr(mm, "compute_graph_scores", compute_graph_scores); prune_graph = getattr(mm, "prune_graph", prune_graph)
            except Exception: pass
        if compute_graph_scores:
            rep, comp = compute_graph_scores(g); info.update(replacement=round(float(rep), 3), completeness=round(float(comp), 3))
        if prune_graph:
            pr = prune_graph(g, 0.8, 0.98); nsel = len(g.selected_features)
            keepi = pr.node_mask[:nsel].nonzero().flatten().tolist()
            feats = g.active_features[g.selected_features[keepi]].tolist()
            info["pruned_features"] = len(keepi); info["pruned_by_layer"] = {str(l): sum(1 for f in feats if f[0] == l) for l in sorted({f[0] for f in feats})}
        graphs.append(info); print("graph", info, flush=True)
    res["graphs"] = graphs
except Exception as e:
    import traceback; traceback.print_exc()
    res["graphs_error"] = f"{type(e).__name__}: {str(e)[:400]}"
emit("newest_gpu_attribution", res)
