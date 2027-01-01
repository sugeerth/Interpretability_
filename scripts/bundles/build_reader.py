"""Train an activation reader on agent models and store one bundle.   python scripts/bundles/build_reader.py [model ids...]"""
import gc
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from prism.backend import WhiteBoxModel  # noqa: E402
from prism.reader import build_dataset, collect, cross_model, study  # noqa: E402

OUT = ROOT / "web" / "bundles"
MODELS = ["Qwen/Qwen2.5-0.5B-Instruct", "unsloth/Llama-3.2-1B-Instruct", "HuggingFaceTB/SmolLM2-360M-Instruct",
          "Qwen/Qwen3-0.6B", "ibm-granite/granite-3.0-1b-a400m-instruct", "Qwen/Qwen3.5-0.8B", "LiquidAI/LFM3-1.7B"]
path = OUT / "reader.json"
old = {x["model"]["name"]: x for x in json.loads(path.read_text())["models"]} if path.exists() else {}
data = build_dataset()
for name in sys.argv[1:] or MODELS:
    t0 = time.time()
    saved = Path(f"/tmp/claude-0/reader-{name.split('/')[-1]}.pt")
    m = WhiteBoxModel.load(name)
    if saved.exists():                               # activations already collected: only re-fit
        got = torch.load(saved)
    else:
        got = collect(m, data, progress=lambda k, n: print(f"  {name} {k}/{n} {round(time.time() - t0)}s", flush=True))
        torch.save(got, saved)
    x = study(m, data, got=got)
    old[name] = x
    print(name, "N", x["n_examples"], "test", x["n_test"], json.dumps(x["current_tool"]), flush=True)
    print("  next tool", x["next_tool"], "order", x["order_generalisation"], flush=True)
    print("  alarm", x["wrong_call_alarm"], "guidance", {k: v for k, v in x["guidance"].items() if k != "examples"}, flush=True)
    print("  probe now", x["probe_now_by_layer"], flush=True); print("  probe next", x["probe_next_by_layer"], flush=True)
    del m; gc.collect()
    path.write_text(json.dumps(dict(kind="reader", n_examples=len(data), models=[old[n] for n in MODELS if n in old] + [v for k, v in old.items() if k not in MODELS]),
                               ensure_ascii=False, separators=(",", ":"), allow_nan=False))
runs = []
for name in MODELS:
    f = Path(f"/tmp/claude-0/reader-{name.split('/')[-1]}.pt")
    if f.exists():
        runs.append(dict(name=name, got=torch.load(f)))
if len(runs) >= 2:
    cm = cross_model(runs, data)
    for f in cm["folds"]:
        print("held out", f["held_out"], f["right_tool"], f["next_tool"], f["alarm"], flush=True)
    d = json.loads(path.read_text()); d["across"] = cm
    path.write_text(json.dumps(d, ensure_ascii=False, separators=(",", ":"), allow_nan=False))
idx = json.loads((OUT / "index.json").read_text())
if not any(x["kind"] == "reader" for x in idx):
    idx.append(dict(id="reader", title="Activation reader", kind="reader"))
    (OUT / "index.json").write_text(json.dumps(idx, indent=1))
print("done")
