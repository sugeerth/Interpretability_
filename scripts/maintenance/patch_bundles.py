"""Add fields introduced after a bundle was computed, without recomputing the whole sweep."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from prism import methods as M                 # noqa: E402
from prism.workspace import Workspace          # noqa: E402

root = Path(__file__).resolve().parents[2] / "web" / "bundles"
ws = Workspace(max_models=1)
for f in sorted(root.glob("*.json")):
    b = json.loads(f.read_text())
    if not isinstance(b, dict) or b.get("kind") != "sweep" or "attention_last" in b:
        continue
    req = b.get("request", {})
    m = ws.model(b["model"]["name"])
    task = M.make_task(m, b["prompt"], req.get("target"), req.get("contrast"))
    b["attention_last"] = M.attention_last(m, task)
    f.write_text(json.dumps(b, ensure_ascii=False, separators=(",", ":")))
    print("patched", f.name, f.stat().st_size // 1024, "KB")

# ---- circuits: summary metrics for stored curves; stability for task-level circuits (recomputed, deterministic)
from prism.circuit import curve_metrics          # noqa: E402
from prism.evals import run_benchmark            # noqa: E402

for f in sorted(root.glob("*.json")):
    b = json.loads(f.read_text())
    c = b.get("circuit") if isinstance(b, dict) else None
    if not c or "faithfulness" not in c:
        continue
    if b.get("kind") == "corpus" and not c.get("stability"):
        name = "greater_than" if "greater" in f.name else "ioi"
        res = run_benchmark(ws, name, c["n_prompts"])
        b["circuit"], b["circuit_benchmark"] = res["circuit"], res["score"]
    elif "area_under" not in c["faithfulness"]:
        c["faithfulness"].update(curve_metrics(c["faithfulness"]["curve"], c["n_components"]))
    else:
        continue
    f.write_text(json.dumps(b, ensure_ascii=False, separators=(",", ":")))
    print("patched circuit", f.name)

# ---- circuits: ranking choice and exact pruning (recomputed; other sections untouched)
from prism.circuit import discover_circuit      # noqa: E402
from prism.workspace import summarize           # noqa: E402

for f in sorted(root.glob("*.json")):
    b = json.loads(f.read_text())
    c = b.get("circuit") if isinstance(b, dict) else None
    if not c or "ranking" in c:
        continue
    if b.get("kind") == "corpus":
        name = "greater_than" if "greater" in f.name else "ioi"
        res = run_benchmark(ws, name, c["n_prompts"])
        b["circuit"], b["circuit_benchmark"] = res["circuit"], res["score"]
    else:
        req = b.get("request", {})
        m = ws.model(b["model"]["name"])
        task = M.make_task(m, b["prompt"], req.get("target"), req.get("contrast"))
        b["circuit"] = discover_circuit(m, task, m.encode(b["corrupt_prompt"]), steps=3, n_random=3)
        b["findings"] = summarize(b)
    f.write_text(json.dumps(b, ensure_ascii=False, separators=(",", ":")))
    print("patched pruning", f.name)

# ---- exact token-replacement scores
for f in sorted(root.glob("*.json")):
    b = json.loads(f.read_text())
    if not isinstance(b, dict) or b.get("kind") != "sweep" or "replacement" in b["input_attribution"]:
        continue
    req = b.get("request", {})
    m = ws.model(b["model"]["name"])
    task = M.make_task(m, b["prompt"], req.get("target"), req.get("contrast"))
    ia, rep = b["input_attribution"], M.token_replacement(m, task)
    ia.update(replacement=rep["scores"], replacement_spread=rep["spread"], replacement_tokens=rep["tokens"],
              recommended="integrated_gradients" if ia.get("ig_relative_error", 0) <= 0.2 else "replacement")
    b["findings"] = summarize(b)
    f.write_text(json.dumps(b, ensure_ascii=False, separators=(",", ":")))
    print("patched replacement", f.name, ia["recommended"])

# ---- details on demand: per-layer words and neurons, per-token development, corpus examples for neurons
by_model = {}
for f in sorted(root.glob("*.json")):
    b = json.loads(f.read_text())
    if isinstance(b, dict) and b.get("kind") == "sweep" and ("layers" not in b or "examples" not in b["layers"][0]["neurons"][0]):
        by_model.setdefault(b["model"]["name"], []).append(f)
if by_model:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    corpus = [x["text"] for x in pq.read_table(hf_hub_download("Salesforce/wikitext", "wikitext-2-raw-v1/test-00000-of-00001.parquet",
                                                                 repo_type="dataset")).to_pylist() if len(x["text"]) > 200][:160]
for name, files in by_model.items():
    m = ws.model(name)
    loaded = []
    for f in files:
        b = json.loads(f.read_text())
        req = b.get("request", {})
        task = M.make_task(m, b["prompt"], req.get("target"), req.get("contrast"))
        b["layers"] = M.layer_details(m, task)
        b["tokens_detail"] = M.token_details(m, task)
        loaded.append((f, b))
    wanted = {}
    for _, b in loaded:
        for L in b["layers"]:
            wanted.setdefault(L["layer"], set()).update(n["index"] for n in L["neurons"])
    wanted = {l: sorted(v) for l, v in wanted.items()}
    ex = M.neuron_examples(m, wanted, corpus)
    for f, b in loaded:
        for L in b["layers"]:
            for n in L["neurons"]:
                n["examples"] = ex.get((L["layer"], n["index"]), [])
        f.write_text(json.dumps(b, ensure_ascii=False, separators=(",", ":")))
        print("patched details", f.name, f.stat().st_size // 1024, "KB", flush=True)
