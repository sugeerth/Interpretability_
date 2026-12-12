"""Add the attribution suite to stored sweep bundles that lack it (one model in memory at a time).

    python scripts/maintenance/patch_attribution.py [bundle ids...]
"""
import gc
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from prism import methods as M  # noqa: E402
from prism.attribution import attribution_suite, neuron_to_prediction  # noqa: E402
from prism.backend import WhiteBoxModel  # noqa: E402
from prism.workspace import summarize  # noqa: E402

OUT = ROOT / "web" / "bundles"
idx = [x for x in json.loads((OUT / "index.json").read_text()) if x["kind"] == "sweep" and (not sys.argv[1:] or x["id"] in sys.argv[1:])]
todo = {}
for x in idx:
    b = json.loads((OUT / f"{x['id']}.json").read_text())
    if "methods" not in (b.get("attribution") or {}) or sys.argv[1:]:
        todo.setdefault(b["model"]["name"], []).append(x["id"])
for name, ids in todo.items():
    m = WhiteBoxModel.load(name)
    for bid in ids:
        p = OUT / f"{bid}.json"
        b = json.loads(p.read_text())
        rq = b["request"]
        task = M.make_task(m, rq["prompt"], rq.get("target"), rq.get("contrast"))
        b["attribution"] = attribution_suite(m, task, b["input_attribution"])
        b["neuron_paths"] = neuron_to_prediction(m, task, b["dla"]["neurons"][:6])
        keep = [f for f in b["findings"] if f.get("evidence") != "attribution"]
        new = [f for f in summarize(b) if f.get("evidence") == "attribution"]
        pos = next((i for i, f in enumerate(keep) if f.get("evidence") == "input_attribution"), 1) + 1
        b["findings"] = keep[:pos] + new + keep[pos:]
        p.write_text(json.dumps(b, ensure_ascii=False, separators=(",", ":"), allow_nan=False))
        a = b["attribution"]
        print(bid, "best:", a["best"], {x["method"]: x["deletion_score"] for x in a["methods"]}, "random", a["random_deletion_score"],
              "drift", a["flow"]["relevance"]["conservation_error"], a["flow"]["gradient"]["conservation_error"], flush=True)
    del m; gc.collect()
