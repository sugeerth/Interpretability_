# Second pass on Qwen3.5-2B two-hop prompts: (A) the vLLM screen, tensor-parallel over both GPUs, in its own virtualenv;
# (B) statetrace attribution graphs, exact through the Gated DeltaNet state, in a fresh process so nothing else holds GPU memory.
# Graphs for three prompts the model gets right and three where it repeats the city.
import json, os, subprocess, sys, time
MODEL, TC = "Qwen/Qwen3.5-2B", "Fealtyy/statetrace-qwen3.5-2b-transcoders"
prev = None
try:
    import urllib.request
except Exception: pass
res = dict(kind="newest_gpu_graphs", date=time.strftime("%Y-%m-%d"), model=MODEL, transcoders=TC, gpus=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
HOPS = [("Dallas", "Texas", "Austin"), ("New Orleans", "Louisiana", "Baton Rouge"), ("Milwaukee", "Wisconsin", "Madison"), ("Chicago", "Illinois", "Springfield"),
        ("Miami", "Florida", "Tallahassee"), ("Philadelphia", "Pennsylvania", "Harrisburg"), ("Seattle", "Washington", "Olympia"), ("Omaha", "Nebraska", "Lincoln"),
        ("Memphis", "Tennessee", "Nashville"), ("Tucson", "Arizona", "Phoenix"), ("Portland", "Oregon", "Salem"), ("Cleveland", "Ohio", "Columbus")]
two = lambda c: f"Fact: the capital of the state containing {c} is"
# ---- A. vLLM
VL = '''
import json, torch
from vllm import LLM, SamplingParams
ps = json.load(open("/kaggle/working/vl_in.json"))
llm = LLM(model="%s", dtype="half", tensor_parallel_size=torch.cuda.device_count(), gpu_memory_utilization=0.85, max_model_len=512, enforce_eager=True)
t = __import__("time").time()
s = llm.generate(ps, SamplingParams(temperature=0.8, n=32, max_tokens=6, seed=0))
json.dump(dict(samples=[[c.text for c in o.outputs] for o in s], seconds=__import__("time").time() - t), open("/kaggle/working/vl_out.json", "w"))
''' % MODEL
json.dump([two(c) for c, s, a in HOPS], open("/kaggle/working/vl_in.json", "w"))
t0 = time.time()
try:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "virtualenv"], check=True)
    subprocess.run([sys.executable, "-m", "virtualenv", "-q", "/kaggle/working/vv"], check=True)
    r = subprocess.run(["/kaggle/working/vv/bin/pip", "install", "-q", "vllm"], capture_output=True, text=True); print("pip vllm", r.returncode, r.stderr[-400:], flush=True)
    open("/kaggle/working/vl.py", "w").write(VL)
    r = subprocess.run(["/kaggle/working/vv/bin/python", "/kaggle/working/vl.py"], capture_output=True, text=True, timeout=3000)
    if r.returncode: raise RuntimeError(r.stderr[-1500:])
    vl = json.load(open("/kaggle/working/vl_out.json"))
    res["vllm"] = dict(engine=f"vLLM, tensor parallel over {torch.cuda.device_count()} GPUs", samples_per_prompt=32, generate_seconds=round(vl["seconds"], 2),
                       rows=[dict(city=c, capital=a, p_capital=round(sum(a.split()[0].lower() in t.lower() for t in S) / len(S), 3), p_city=round(sum(c.split()[0].lower() in t.lower() for t in S) / len(S), 3))
                             for (c, s, a), S in zip(HOPS, vl["samples"])])
except Exception as e:
    res["vllm_error"] = f"{type(e).__name__}: {str(e)[-1200:]}"
print("vllm", res.get("vllm", res.get("vllm_error"))if True else "", round(time.time() - t0), "s", flush=True)
emit("newest_gpu_graphs", res)
# ---- B. statetrace graphs in a fresh process
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "git+https://github.com/Madhav-Bhanushali/statetrace"], check=False)
GR = r'''
import json, sys, torch
from safetensors import safe_open
from huggingface_hub import hf_hub_download
from statetrace.replacement import ReplacementModel
from statetrace.attribution import attribute
from statetrace.graph import prune_graph, compute_graph_scores, compute_node_influence
MODEL, TC = sys.argv[1], sys.argv[2]; prompts = json.loads(sys.argv[3])
rm = ReplacementModel.from_pretrained(MODEL, TC, local_files_only=False, device="cuda:0"); rm.prepend_special = False
tok = rm.tokenizer if hasattr(rm, "tokenizer") else __import__("transformers").AutoTokenizer.from_pretrained(MODEL)
W_U = rm.model.get_output_embeddings().weight.detach() if hasattr(rm, "model") else None
dec = {}
def label(l, f):
    if W_U is None: return []
    if l not in dec: dec[l] = safe_open(hf_hub_download(TC, f"layer_{l}.safetensors"), "pt")
    w = dec[l].get_slice("W_dec")[f].to(W_U.device, W_U.dtype)
    return [tok.decode([t]) for t in (w @ W_U.T).topk(6).indices.tolist()]
out = []
for p in prompts:
    torch.cuda.empty_cache()
    try:
        g = attribute(p, rm, max_feature_nodes=2048, batch_size=32)
        rep, comp = compute_graph_scores(g); pr = prune_graph(g, 0.8, 0.98)
        nF, nT, nL = len(g.selected_features), len(g.input_tokens), len(g.logit_targets)
        A = g.adjacency_matrix; lw = torch.zeros(A.shape[0], device=A.device); lw[-nL:] = g.logit_probabilities.to(A.device)
        infl = compute_node_influence(A, lw)
        toks = [tok.decode([t]) for t in g.input_tokens.tolist()]
        keep = pr.node_mask[:nF].nonzero().flatten()
        order = keep[infl[:nF][keep].argsort(descending=True)].tolist()
        feats = []
        for i in order[:14]:
            l, pos, f = g.active_features[g.selected_features[i]].tolist()
            feats.append(dict(layer=l, pos=pos, token=toks[pos], feature=f, influence=round(float(infl[i]), 4), promotes=label(l, f)))
        err = infl[nF:nF + nT * g.cfg.n_layers].sum(); tokinf = infl[nF + nT * g.cfg.n_layers: nF + nT * g.cfg.n_layers + nT]
        tot = float(infl[:nF].sum() + err + tokinf.sum())
        allk = [g.active_features[g.selected_features[i]].tolist() for i in keep.tolist()]
        out.append(dict(prompt=p, tokens=toks, top_logits=[(t.token_str, round(float(q), 4)) for t, q in zip(g.logit_targets, g.logit_probabilities.tolist())][:5],
                        replacement=round(rep, 3), completeness=round(comp, 3), active=int(len(g.active_features)), nodes=nF, pruned=int(len(keep)), edges_kept=int(pr.edge_mask.sum()),
                        pruned_by_layer={str(l): sum(1 for x in allk if x[0] == l) for l in sorted({x[0] for x in allk})},
                        pruned_by_pos={toks[pp]: sum(1 for x in allk if x[1] == pp) for pp in sorted({x[1] for x in allk})},
                        share=dict(features=round(float(infl[:nF].sum()) / tot, 3), errors=round(float(err) / tot, 3), tokens=round(float(tokinf.sum()) / tot, 3)),
                        token_influence={toks[i]: round(float(v) / tot, 4) for i, v in enumerate(tokinf.tolist())}, features=feats))
        print("graph", p, rep, comp, len(keep), flush=True)
    except Exception as e:
        import traceback; traceback.print_exc(); out.append(dict(prompt=p, error=f"{type(e).__name__}: {str(e)[:300]}"))
    json.dump(out, open("/kaggle/working/graphs.json", "w"))
'''
open("/kaggle/working/gr.py", "w").write(GR)
env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
picked = [h for h in HOPS if h[0] in ("Dallas", "New Orleans", "Milwaukee", "Chicago", "Miami", "Philadelphia")]
r = subprocess.run([sys.executable, "/kaggle/working/gr.py", MODEL, TC, json.dumps([two(c) for c, s, a in picked])], env=env, capture_output=True, text=True, timeout=7000)
print(r.stdout[-3000:], r.stderr[-3000:], flush=True)
try:
    res["graphs"] = json.load(open("/kaggle/working/graphs.json"))
    for g, (c, s, a) in zip(res["graphs"], picked): g.update(city=c, state=s, capital=a)
except Exception as e:
    res["graphs_error"] = f"{type(e).__name__}: " + r.stderr[-800:]
emit("newest_gpu_graphs", res)
