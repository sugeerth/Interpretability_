"""Add head internals and residual geometry to stored sweep bundles (one model in memory at a time).

    python scripts/maintenance/patch_internals.py [bundle ids...]
"""
import gc
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from prism import methods as M  # noqa: E402
from prism.backend import WhiteBoxModel  # noqa: E402
from prism.internals import internals  # noqa: E402
from prism.workspace import summarize  # noqa: E402

OUT = ROOT / "web" / "bundles"
idx = [x for x in json.loads((OUT / "index.json").read_text()) if x["kind"] == "sweep" and (not sys.argv[1:] or x["id"] in sys.argv[1:])]
todo = {}
for x in idx:
    todo.setdefault(json.loads((OUT / f"{x['id']}.json").read_text())["model"]["name"], []).append(x["id"])
for name, ids in todo.items():
    try:
        m = WhiteBoxModel.load(name)
    except Exception as e:
        print(name, "SKIPPED", type(e).__name__, str(e)[:120], flush=True)
        continue
    for bid in ids:
        p = OUT / f"{bid}.json"
        b = json.loads(p.read_text())
        rq = b["request"]
        task = M.make_task(m, rq["prompt"], rq.get("target"), rq.get("contrast"))
        b["internals"] = internals(m, task, b["dla"])
        keep = [f for f in b["findings"] if f.get("evidence") != "internals"]
        new = [f for f in summarize(b) if f.get("evidence") == "internals"]
        pos = next((i for i, f in enumerate(keep) if f.get("evidence") == "attention"), len(keep) - 1) + 1
        b["findings"] = keep[:pos] + new + keep[pos:]
        p.write_text(json.dumps(b, ensure_ascii=False, separators=(",", ":"), allow_nan=False))
        hs = b["internals"]["heads"]
        print(bid, [(h["layer"], h["head"], h.get("exact"), h.get("behaviour", h.get("why", ""))[:28]) for h in hs], "grows", b["internals"]["residual"]["growth"], flush=True)
    del m; gc.collect()
print("done")
