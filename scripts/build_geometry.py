"""Build web/bundles/geometry_tools.json: the geometry of the tool decision on small open chat models (CPU)."""
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prism.backend import WhiteBoxModel  # noqa: E402
from prism.geometry import tool_geometry  # noqa: E402

MODELS = sys.argv[1:] or ["Qwen/Qwen2.5-0.5B-Instruct"]
OUT = Path(__file__).resolve().parents[1] / "web" / "bundles" / "geometry_tools.json"
torch.set_num_threads(4)
old = json.loads(OUT.read_text()) if OUT.exists() else {"kind": "geometry", "models": []}
for name in MODELS:
    t0 = time.time()
    m = WhiteBoxModel.load(name, trust_remote_code=False)
    r = tool_geometry(m)
    r["seconds"] = round(time.time() - t0)
    old["models"] = [x for x in old["models"] if x["model"] != name] + [r]
    old.update(kind="geometry", method="prism/geometry.py:tool_geometry", position="last prompt token, before the assistant writes anything")
    OUT.write_text(json.dumps(old, indent=1, allow_nan=False))
    print("wrote", name, r["seconds"], "s", flush=True)
