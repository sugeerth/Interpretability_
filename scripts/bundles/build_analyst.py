"""Run the analyst agent on stored examples and keep its trace with them.   python scripts/bundles/build_analyst.py [bundle ids...]"""
import gc
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from prism.agent.analyst import Gateway, Memory, analyse  # noqa: E402
from prism.attribution import sequence_attribution  # noqa: E402
from prism.workspace import Workspace  # noqa: E402

OUT = ROOT / "web" / "bundles"
ids = [a for a in sys.argv[1:] if not a.startswith("--")] or [x["id"] for x in json.loads((OUT / "index.json").read_text()) if x["kind"] == "sweep"]
idx = json.loads((OUT / "index.json").read_text())
for bid in ids:
    p = OUT / f"{bid}.json"
    b = json.loads(p.read_text())
    if "--missing" in sys.argv and len(((b.get("analyst") or {}).get("findings")) or []) >= 9:
        continue
    ws = Workspace(max_models=1)
    name = b["model"]["name"]
    try:
        ws.model(name)
    except Exception as e:                       # one model failing to load must not stop the rest
        print(bid, "SKIPPED:", type(e).__name__, str(e)[:160], flush=True)
        continue
    res = analyse(name, ws=ws, bundle=b, memory=Memory(str(ROOT / ".prism" / "memory.json")), gateway=Gateway(max_calls=16, max_seconds=1500), depth=2, health=False,
                  on_step=lambda s: print(f"  [{s['n']}] {s['tool']} {s.get('result', s.get('error', s['gateway']['reason']))}", flush=True))
    b["analyst"] = res
    rq = b["request"]
    m = ws.model(name)
    if isinstance(rq.get("target"), str) and rq["target"] and "|" not in rq["target"] and len(m.tok(rq["target"], add_special_tokens=False).input_ids) > 1:
        b["sequence_attribution"] = sequence_attribution(m, rq["prompt"], rq["target"])
        print("  whole-answer attribution:", b["sequence_attribution"]["answer_tokens"], b["sequence_attribution"]["probability"], b["sequence_attribution"]["first_token_share"], flush=True)
    p.write_text(json.dumps(b, ensure_ascii=False, separators=(",", ":"), allow_nan=False))
    for x in idx:
        if x["id"] == bid:
            x["analyst"] = True
    print(bid, res["summary"], flush=True)
    for f in res["findings"]:
        print("   ", f["status"], "|", f["claim"], f["evidence"][:150], flush=True)
    m = ws = None; gc.collect()
(OUT / "index.json").write_text(json.dumps(idx, indent=1))
print("done")
