"""Health-probe several models and store one bundle.   python scripts/bundles/build_health.py [model ids...]"""
import gc
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from prism.backend import WhiteBoxModel  # noqa: E402
from prism.health import health_scan, report  # noqa: E402

OUT = ROOT / "web" / "bundles"
MODELS = ["ibm-granite/granite-3.0-1b-a400m-base", "Qwen/Qwen3.5-0.8B-Base", "gpt2", "HuggingFaceTB/SmolLM2-135M"]
path = OUT / "health.json"
old = {x["model"]["name"]: x for x in json.loads(path.read_text())["models"]} if path.exists() else {}
for name in sys.argv[1:] or MODELS:
    m = WhiteBoxModel.load(name)
    old[name] = health_scan(m)
    print(report(old[name]), flush=True)
    del m; gc.collect()
    path.write_text(json.dumps(dict(kind="health", models=[old[n] for n in MODELS if n in old] + [v for k, v in old.items() if k not in MODELS]), ensure_ascii=False, separators=(",", ":"), allow_nan=False))
idx = json.loads((OUT / "index.json").read_text())
if not any(x["kind"] == "health" for x in idx):
    idx.append(dict(id="health", title="Health probe", kind="health"))
    (OUT / "index.json").write_text(json.dumps(idx, indent=1))
print("done")
