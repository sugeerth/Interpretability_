"""Check a list of open-weights models and store a result bundle (and optionally one example sweep each).

    python scripts/bundles/build_models.py                 # check every model in MODELS
    python scripts/bundles/build_models.py --sweep         # also store an example for models that pass and have none
"""
import argparse
import gc
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from prism.compat import PROMPT, check_model  # noqa: E402
from prism.workspace import Workspace  # noqa: E402

OUT = ROOT / "web" / "bundles"
MODELS = [
    "gpt2", "distilgpt2", "EleutherAI/pythia-70m", "EleutherAI/gpt-neo-125m",
    "HuggingFaceTB/SmolLM2-135M", "HuggingFaceTB/SmolLM2-360M", "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "Qwen/Qwen2.5-0.5B", "Qwen/Qwen3-0.6B-Base", "unsloth/Llama-3.2-1B", "unsloth/gemma-3-270m", "unsloth/gemma-3-1b-pt",
    "tiiuae/Falcon3-1B-Base", "deepseek-ai/deepseek-coder-1.3b-base", "ibm-granite/granite-3.0-1b-a400m-base",
    "microsoft/phi-1_5", "facebook/opt-125m", "bigscience/bloom-560m", "LiquidAI/LFM2-350M",
]
NAMES = ["Mary", "Tom", "Anna", "Sarah", "James", "Paul", "David", "Mark"]


def ioi(m):
    """An indirect-object prompt whose names are single tokens for this tokenizer and whose clean and corrupted forms align."""
    for a in NAMES:
        p = f"When {a} and John went to the store, John gave a drink to"
        c = f"When {a} and John went to the store, {a} gave a drink to"
        if len(m.tok(" " + a, add_special_tokens=False).input_ids) == 1 and len(m.tok(" John", add_special_tokens=False).input_ids) == 1 \
                and m.encode(p).shape == m.encode(c).shape:
            return dict(prompt=p, target=" " + a, contrast=" John", corrupt=c)
    return None


ap = argparse.ArgumentParser()
ap.add_argument("models", nargs="*")
ap.add_argument("--sweep", action="store_true")
a = ap.parse_args()
ws = Workspace(max_models=1)
path = OUT / "models.json"
old = {x["model"]: x for x in json.loads(path.read_text())["models"]} if path.exists() else {}
idx = json.loads((OUT / "index.json").read_text())
for x in idx:                                    # every stored sweep names its model, so the page can switch by model
    if x["kind"] == "sweep" and "model" not in x:
        x["model"] = json.loads((OUT / f"{x['id']}.json").read_text())["model"]["name"]
for name in a.models or MODELS:
    t0 = time.time()
    m = None; ws.models.clear(); gc.collect()            # never hold two models at once
    try:
        m = ws.model(name)
    except Exception as e:
        old[name] = dict(model=name, ok=False, checks=[], error=f"{type(e).__name__}: {str(e)[:240]}")
        print(name, "LOAD FAILED", old[name]["error"][:200], flush=True)
        continue
    res = check_model(name, model=m)
    old[name] = res
    print(name, "ok" if res["ok"] else "FAIL", [c["name"] for c in res["checks"] if not c["ok"]], res.get("error", ""), round(time.time() - t0), "s", flush=True)
    if a.sweep and res["ok"] and not any(x.get("model") == name for x in idx):
        kw = ioi(m)
        if kw:
            try:
                b = ws.sweep(model=name, **kw)
                b["request"] = dict(kw, model=name)
                bid = "m-" + name.split("/")[-1].lower().replace(".", "").replace("_", "-")
                (OUT / f"{bid}.json").write_text(json.dumps(b, ensure_ascii=False, separators=(",", ":"), allow_nan=False))
                pos = max(i for i, x in enumerate(idx) if x["kind"] == "sweep") + 1
                idx.insert(pos, dict(id=bid, title=f"{name.split('/')[-1]} · indirect object", kind="sweep", model=name))
                print("  stored", bid, round(time.time() - t0), "s", "dla", b["dla"]["total"], b["dla"].get("constant"), b["predictions"]["metric"], flush=True)
            except Exception as e:
                print("  sweep failed", type(e).__name__, str(e)[:200], flush=True)
    order = {n: i for i, n in enumerate(MODELS)}
    rows = sorted(old.values(), key=lambda x: (not x["ok"], order.get(x["model"], 99)))
    path.write_text(json.dumps(dict(kind="models", prompt=PROMPT, models=rows), ensure_ascii=False, separators=(",", ":"), allow_nan=False))
    if not any(x["kind"] == "models" for x in idx):
        idx.append(dict(id="models", title="Model support", kind="models"))
    (OUT / "index.json").write_text(json.dumps(idx, indent=1))
print("done")
