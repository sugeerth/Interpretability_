"""Trace LoRA fine-tuning and reinforcement learning on a tool-choice task and store one bundle.

    python scripts/bundles/build_tuning.py [model id] [steps]
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from prism.backend import WhiteBoxModel  # noqa: E402
from prism.tuning import tune  # noqa: E402

OUT = ROOT / "web" / "bundles"
name = sys.argv[1] if len(sys.argv) > 1 else "ibm-granite/granite-3.0-1b-a400m-instruct"
steps = int(sys.argv[2]) if len(sys.argv) > 2 else 30
m = WhiteBoxModel.load(name)
runs = []
for method in ("supervised", "reinforcement"):
    t0 = time.time()
    runs.append(tune(m, method, steps=steps, every=max(1, steps // 3), say=lambda s: print(s, round(time.time() - t0), "s", flush=True)))
    (OUT / "tuning.json").write_text(json.dumps(dict(kind="tuning", model=m.info(), runs=runs), ensure_ascii=False, separators=(",", ":"), allow_nan=False))
idx = json.loads((OUT / "index.json").read_text())
if not any(x["kind"] == "tuning" for x in idx):
    idx.append(dict(id="tuning", title="LoRA and RL on a mixture-of-experts agent", kind="tuning"))
    (OUT / "index.json").write_text(json.dumps(idx, indent=1))
print("done")
