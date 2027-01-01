"""Run the head-role study on several models and store one bundle.   python scripts/bundles/build_study.py [model ids...]"""
import gc
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from prism.backend import WhiteBoxModel  # noqa: E402
from prism.study import ROLES, motif_study  # noqa: E402

OUT = ROOT / "web" / "bundles"
MODELS = ["gpt2", "EleutherAI/pythia-70m", "HuggingFaceTB/SmolLM2-135M", "HuggingFaceTB/SmolLM2-360M", "unsloth/gemma-3-270m", "Qwen/Qwen3-0.6B-Base",
          "unsloth/Llama-3.2-1B", "ibm-granite/granite-3.0-1b-a400m-base"]
path = OUT / "study.json"
old = {x["model"]["name"]: x for x in json.loads(path.read_text())["models"]} if path.exists() else {}
for name in sys.argv[1:] or MODELS:
    t0 = time.time()
    try:
        m = WhiteBoxModel.load(name)
    except Exception as e:
        print(name, "SKIPPED", type(e).__name__, str(e)[:120], flush=True)
        continue
    s = motif_study(m, n_prompts=40)
    old[name] = s
    cs = s["copy_suppression"]
    print(name, round(time.time() - t0), "s | right", s["model_right"], "exact", s["exact_share"], "| motif", s["motif_present"], s["motif_ci"],
          "| stability", s["stability"]["observed"], "vs shuffled", s["stability"]["shuffled"], "heads", s["stability"]["heads"], flush=True)
    print("   roles", {k: (v["n"], v.get("confirmed"), v.get("median_measured_over_credited"), v.get("mean_depth")) for k, v in s["roles"].items()}, flush=True)
    print("   copy suppression", cs, flush=True)
    del m; gc.collect()
    path.write_text(json.dumps(dict(kind="study", roles=ROLES, models=[old[n] for n in MODELS if n in old] + [v for k, v in old.items() if k not in MODELS]),
                               ensure_ascii=False, separators=(",", ":"), allow_nan=False))
idx = json.loads((OUT / "index.json").read_text())
if not any(x["kind"] == "study" for x in idx):
    idx.append(dict(id="study", title="Study: what the answer-writing heads do", kind="study"))
    (OUT / "index.json").write_text(json.dumps(idx, indent=1))
print("done")
