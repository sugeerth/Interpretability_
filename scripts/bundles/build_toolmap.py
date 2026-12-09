"""Map every tool call to its equation on several chat models and store one bundle.

    python scripts/bundles/build_toolmap.py [model ids...]
"""
import gc
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from prism.backend import WhiteBoxModel  # noqa: E402
from prism.toolmap import PREFIX, REQUESTS, SYSTEM, TOOLS, compare_models, tool_chains, tool_map  # noqa: E402

OUT = ROOT / "web" / "bundles"
MODELS = ["Qwen/Qwen2.5-0.5B-Instruct", "HuggingFaceTB/SmolLM2-360M-Instruct", "Qwen/Qwen3-0.6B", "Qwen/Qwen3.5-0.8B",
          "unsloth/Llama-3.2-1B-Instruct", "ibm-granite/granite-3.0-1b-a400m-instruct", "LiquidAI/LFM3-1.7B"]
path = OUT / "toolmap.json"
old = {x["model"]["name"]: x for x in json.loads(path.read_text())["models"]} if path.exists() else {}
for name in sys.argv[1:] or MODELS:
    t0 = time.time()
    try:
        m = WhiteBoxModel.load(name)
        old[name] = tool_map(m)
        x = old[name]
        x["multi_step"] = tool_chains(m)
        ms = x["multi_step"]
        print("   multi-step", f"{ms['n_correct']}/{ms['n_steps']} right, later steps {ms['later_correct']}/{ms['later_steps']}, repeats {ms['repeats']}", "lean on steps", ms["mean_lean_on_steps"], "results", ms["mean_lean_on_results"], "request", ms["mean_lean_on_request"], flush=True)
        print(name, f"{x['n_correct']}/{x['n_calls']} right", "exact", x["all_exact"], "readable at", x["mean_readable_depth"], "attention share", x["mean_attention_share"],
              x["prompt_format"], "shared heads", len(x["shared_heads"]), round(time.time() - t0), "s", flush=True)
        del m
    except Exception as e:
        import traceback; traceback.print_exc()
        print(name, "FAILED", type(e).__name__, str(e)[:200], flush=True)
    gc.collect()
    rows = [old[n] for n in MODELS if n in old] + [v for k, v in old.items() if k not in MODELS]
    path.write_text(json.dumps(dict(kind="toolmap", system=SYSTEM, prefix=PREFIX, tools=[t["function"] for t in TOOLS], requests=[u for u, _ in REQUESTS],
                                    models=rows, across=compare_models(rows)), ensure_ascii=False, separators=(",", ":"), allow_nan=False))
idx = json.loads((OUT / "index.json").read_text())
if not any(x["kind"] == "toolmap" for x in idx):
    idx.append(dict(id="toolmap", title="Tool calls as equations, across models", kind="toolmap"))
    (OUT / "index.json").write_text(json.dumps(idx, indent=1))
print("done")
